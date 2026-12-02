"""The co-evolution step loop: GRPO plus the two optimizers, installed into verl's trainer by ``cotap/train/trainer_hooks.py``.

    on_step (after the step's rollouts are sampled, replicas asleep, update not run)
      1. validation curve, the step's rollouts from the TransferQueue and their environment replay (``rollout_access``)
      2. communication of the two optimizers over the shared ledger (``optim/communication.py``): the policy side's pilot instructions and the tool side's decision
      3. the tool optimizer starts in a background thread (design and program checks; CPU and the optimizer LLM only)
      4. the pilot answers are sampled with the replicas awake and put into the TransferQueue, where the trainer wrappers pick them up (``optim/pilot.py``)
    on_step_end (after the update, replicas awake with the updated weights)
      wait for the tool optimizer, gate its candidates on the updated model, adopt the passing ones and re-point ``lib/current``: the next step samples with the
      new weights and the new library together.

Step log ``<run>/coevolution/step_NNNN.json``: training reward, rollouts and replay, communication, pilots (instructions, answers, drops, update statistics), tool optimizer
result, gate outcomes, timings.  Every optimizer failure degrades to "skip that part this step" (the error is in the log); training never stops because of the optimizers,
except for the checks that protect the update (replicas asleep, pilot wrappers present, abnormal pilot streak).
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
import traceback
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from cotap.config import Config
from cotap.library import store as library
from cotap.library import versions as library_versions
from cotap.optim import communication as comm_mod
from cotap.optim import gate as GATE
from cotap.optim import ledger as ledger_mod
from cotap.optim import pilot as PILOT
from cotap.optim import policy_io
from cotap.train import rollout_access as RA
from cotap.train.trajectories import TrajectoryReader, trajectory_dir

LOG_NAME = "step_{:04d}.json"
NO_DECISION = {"actions": [], "analysis": "communication failed: no tool operations", "dropped": [], "queries": [], "turns": 0, "card_lines": [], "ops": []}


def mean_training_reward(rows: Sequence[Mapping[str, Any]]) -> Optional[float]:
    """Mean training reward over trajectory records (the environment's strict score), None for no record."""
    vals = [float(r["reward"] if r.get("reward") is not None else (r.get("strict_score") or 0.0)) for r in rows]
    return round(sum(vals) / len(vals), 6) if vals else None


class Replicas:
    """The rollout replicas as the loop sees them, with the one thing verl cannot tell: whether they are awake.  verl's contract: they must be asleep before
    ``update_weights`` and are awake after it.  The hooks mark them asleep after ``on_sample_end`` (verl's own callback sleeps them) and awake after ``on_step_end``;
    ``wake`` / ``sleep`` act only on a state change, so a double call can never resume an already-awake replica."""

    def __init__(self, trainer: Any):
        self.trainer = trainer
        self.awake = False

    def mark_awake(self) -> None:
        self.awake = True

    def mark_asleep(self) -> None:
        self.awake = False

    def wake(self) -> None:
        if not self.awake:
            self.awake = True                 # set BEFORE the wake: a wake that fails half-way is cleaned up by the next sleep()
            self.trainer.checkpoint_manager.update_weights(self.trainer.global_steps)

    def sleep(self) -> None:
        if self.awake:
            self.trainer.checkpoint_manager.sleep_replicas()   # a failing sleep raises and the state stays "awake": the caller must stop, not update with awake replicas
            self.awake = False


class TrainerRunner:
    """Episode runner of the gate on the rollout replicas, with the training rollouts' environment settings (all atomic tools, free mode, final prompt,
    max_turns 6, 4 parallel calls) and generation limits.  Every job is an episode in a thread, each turn one ``generate`` through the trainer's LLM client
    (the replicas batch the concurrent requests).  A job is (question, library path) -- greedy -- or (question, library path, sampling) with sampling = {"temperature",
    "seed", "sample"} (``gate.sampling_spec``): the episode is then sampled at that temperature (top_p 1, top_k -1) and turn k gets the seed ``turn_seed(seed, k)``, so
    sample k of a question draws the same random numbers under the old and under the candidate library.  The old and the candidate library run in one batch."""

    def __init__(self, generate: Callable[[List[int], Any, Dict[str, Any]], Sequence[int]], tokenizer: Any, stream: Any, cache: Any, limits: policy_io.Limits,
                 workers: int = 64, max_turns: int = 6, max_parallel_calls: int = 4, max_side: int = 1024):
        self.generate, self.tok, self.stream, self.cache, self.limits = generate, tokenizer, stream, cache, limits
        self.workers, self.max_turns, self.max_parallel_calls, self.max_side = int(workers), int(max_turns), int(max_parallel_calls), int(max_side)
        self._img: Dict[str, Any] = {}
        self._lock = threading.Lock()
        self.last_stats: Dict[str, Any] = {}

    def image(self, path: str) -> Any:
        with self._lock:
            if path not in self._img:
                if len(self._img) >= 1024:
                    self._img.clear()
                self._img[path] = RA.load_image(path, self.max_side)
            return self._img[path]

    def decode(self, ids: Sequence[int]) -> str:
        text = self.tok.decode(list(ids), skip_special_tokens=False)
        for t in RA.END_TOKENS:
            text = text.replace(t, "")
        return text

    @staticmethod
    def turn_seed(seed: int, turn: int) -> int:
        """The vLLM seed of turn ``turn`` of an episode with base seed ``seed``: crc32 of "seed#turn"."""
        return zlib.crc32(f"{int(seed)}#{int(turn)}".encode())

    def episode(self, q: Mapping[str, Any], lib: str, tag: str, sampling: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
        from cotap.env.agent_env import AgentEnv

        lim = self.limits
        env = AgentEnv(str(lib), max_turns=self.max_turns, max_parallel_calls=self.max_parallel_calls, cache=self.cache,
                       token_counter=lambda s: len(self.tok.encode(s, add_special_tokens=False)))
        msgs = env.reset(q, episode_id=f"gate#{q['qid']}#{tag}")
        ids = list(self.stream.initial(msgs, env.tools))
        image = self.image(q["path"])
        resp = 0
        guard = 0
        temp = float((sampling or {}).get("temperature") or 0.0)           # no sampling spec (or temperature 0): greedy
        base_seed = (sampling or {}).get("seed")
        while not env.done and guard < 4 * self.max_turns + 8:
            guard += 1
            room = min(lim.response_length - resp, lim.max_model_len - len(ids) - 1)
            if room <= 0:
                env.abort("response_length")
                break
            sp = {"temperature": temp, "top_p": 1.0, "top_k": -1, "max_tokens": max(1, min(lim.max_tokens_per_turn, room))}
            if temp > 0 and base_seed is not None:
                sp["seed"] = self.turn_seed(base_seed, guard)
            gen = list(self.generate(ids, image, sp))
            ids += gen
            resp += len(gen)
            obs, done = env.step_text(self.decode(gen))
            if done:
                break
            add = self.stream.append_obs(ids, obs, env.obs_role, env.tools)
            if resp + len(add) >= lim.response_length or len(ids) + len(add) >= lim.max_model_len - 8:
                env.abort("response_length")
                break
            ids += add
            resp += len(add)
        if not env.done:
            env.abort("response_length")
        return {"correct": float(env.scores()["strict_score"] or 0.0) >= 1.0,
                "calls": [str(t["name"]) for t in env.turns if t.get("name") and t.get("kind") in ("atomic", "skill")]}          # the gate logs the changed tool's call rate from these

    def run_jobs(self, jobs: Sequence[Tuple[Any, ...]]) -> List[Dict[str, Any]]:
        """jobs: (question, library path) or (question, library path, sampling).  Each result is {"correct": bool, "calls": [names of the tools called, repeats included]}
        (``gate.paired_eval`` takes this form as well as plain bools)."""
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=max(1, self.workers)) as ex:
            out = list(ex.map(lambda ij: self.episode(ij[1][0], ij[1][1], str(ij[0]), ij[1][2] if len(ij[1]) > 2 else None), enumerate(jobs)))
        self.last_stats = {"episodes": len(jobs), "seconds": round(time.time() - t0, 1)}
        return out

    def __call__(self, questions: Sequence[Mapping[str, Any]], library_path: str, samplings: Optional[Sequence[Optional[Mapping[str, Any]]]] = None) -> List[Dict[str, Any]]:
        """``run_episodes`` of the gate: samplings[i] belongs to questions[i] (None: all greedy)."""
        sp = list(samplings) if samplings is not None else [None] * len(questions)
        return self.run_jobs([(q, library_path, s) for q, s in zip(questions, sp)])


class CoEvolutionLoop:
    """``on_step(trainer, step, replicas)`` at ``on_sample_end``, ``on_step_end(trainer, step, replicas)`` at the step boundary, ``sync(step)`` at ``on_train_begin``.
    Heavy parts are built lazily behind small methods (``_rollouts``, ``_kit``, ``_adapters``, ``_runner``, ``_tool_optimizer``, ``_valset``) so that tests can replace them."""

    ABNORMAL_LIMIT = 3

    def __init__(self, cfg: Config, llm_call: Optional[Callable[[str, str, str], Optional[str]]] = None, session_call: Optional[comm_mod.SessionCall] = None):
        self.cfg = cfg
        self.dir = cfg.loop_dir
        self.dir.mkdir(parents=True, exist_ok=True)
        self.store = library.LibraryStore.create(cfg.lib_root, cfg.h0)
        from cotap.utils import read_jsonl

        self.train_questions = read_jsonl(cfg.data_dir / "train.jsonl")
        self.Q = {str(q["qid"]): q for q in self.train_questions}
        rows = read_jsonl(cfg.data_dir / "train_rows.jsonl")
        self.step_rows = [[str(r["qid"]) for r in rows[i:i + cfg.batch]] for i in range(0, len(rows), cfg.batch)]
        self.reader = TrajectoryReader(trajectory_dir(cfg))
        self.llm_call = llm_call
        if llm_call is None:                              # the process-wide optimizer LLM (cotap/optim/llm.py): the config's llm_* keys, usage file <run>/coevolution/llm_calls.jsonl
            from cotap.optim import llm as LLM

            LLM.configure(LLM.LLMConfig.from_mapping({"llm_model": cfg.llm_model, "llm_effort": cfg.llm_effort, "llm_max_tokens": cfg.llm_max_tokens, "llm_refusal_fallback": cfg.llm_refusal_fallback}, cfg.run_dir))
        self.session_call = session_call if session_call is not None else (comm_mod.sessions_from_call(llm_call) if llm_call is not None else None)
        self._comm: Optional[comm_mod.Communication] = None
        self._tool_opt: Any = None
        self._pilot_cache: Any = None
        self._adapters_cache: Any = None
        self._valset_cache: Optional[List[Dict[str, Any]]] = None
        self._cache: Any = None
        self._synced = False
        self._started: Optional[int] = None              # the step whose tool-optimizer thread is running
        self._reset_tool_opt = False
        self._abnormal_streak = 0                        # consecutive steps in which more than half of the selected pilots did not reach training
        self._logs: Dict[int, Dict[str, Any]] = {}
        self._replicas: Optional[Replicas] = None
        self._val_curve: Any = None

    # ---- verl hook conventions
    def make_replicas(self, trainer: Any) -> Replicas:
        if self._replicas is None:
            self._replicas = Replicas(trainer)
        return self._replicas

    def curve(self) -> Any:
        """The in-training validation curve (built lazily)."""
        if self._val_curve is None:
            from cotap.train.val_curve import ValCurve

            self._val_curve = ValCurve(self.cfg)
        return self._val_curve

    def log_path(self, step: int) -> Path:
        return self.dir / LOG_NAME.format(step)

    def read_log(self, step: int) -> Optional[Dict[str, Any]]:
        try:
            return json.loads(self.log_path(step).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def write_log(self, step: int, log: Mapping[str, Any]) -> None:
        p = self.log_path(step)
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(json.dumps(log, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
        os.replace(tmp, p)

    def sync(self, step: int) -> None:
        """Before the first step of an attempt: logs of steps >= step (an interrupted attempt) are set aside and ``current`` is the library the previous step left."""
        for f in sorted(self.dir.glob("step_*.json")):
            m = re.fullmatch(r"step_(\d+)\.json", f.name)
            if m and int(m.group(1)) >= step:
                os.replace(f, f.with_name(f"{f.name}.from_step{step}.{time.strftime('%Y%m%d-%H%M%S')}"))
        self.curve().truncate(step)                      # the curve lines of an interrupted attempt (steps >= step) are set aside
        self._comm = None                                # the in-memory answers of the interrupted attempt are forgotten; earlier steps are re-read from the trajectory files
        ledger_mod.CardLines(self.dir / "card_lines.json").truncate(step)
        PILOT.clear()                                    # pilot rows of an interrupted attempt can never reach this attempt's batch
        self._abnormal_streak = 0
        s_ = step - 1                                    # the streak of abnormal steps just before ``step`` (read from their logs: a restart keeps it)
        while s_ >= 1 and ((self.read_log(s_) or {}).get("pilots") or {}).get("abnormal"):
            self._abnormal_streak += 1
            s_ -= 1
        prev = self.read_log(step - 1) if step > 1 else None
        v = (prev or {}).get("library_after")
        target = self.store.versions / v if v and (self.store.versions / v).is_dir() else self.store.versions / "v0000"
        self.store.set_current(target)
        self.store.reset_candidate()
        self._reset_tool_opt = True                      # nothing crosses steps in the tool optimizer; a start / restart has no previous step in memory
        if self._tool_opt is not None:
            self._tool_opt.reset()
            self._reset_tool_opt = False
        self._synced = True

    # ---- seams (replaced in tests)
    def trajectories(self, step: int) -> List[Dict[str, Any]]:
        own = set(self.step_rows[step - 1]) if 0 < step <= len(self.step_rows) else set()
        return [r for r in self.reader.take(step) if str(r.get("qid")) in own]

    def _tool_cache(self) -> Any:
        if self._cache is None:
            from cotap.env.agent_env import ToolCache

            self._cache = ToolCache()
        return self._cache

    def _rollouts(self, trainer: Any, step: int, rows: Sequence[Mapping[str, Any]]) -> List[RA.Rollout]:
        return RA.get_step_rollouts(trainer, None, records=RA.index_records(rows), questions=self.Q, step=step)

    def _kit(self, trainer: Any, lib_dir: Path) -> RA.ReplayKit:
        return RA.make_kit(trainer, str(lib_dir), self.Q, cache=self._tool_cache())

    def _adapters(self, trainer: Any) -> Tuple[Callable[..., List[int]], policy_io.Limits]:
        if self._adapters_cache is None:
            self._adapters_cache = policy_io.make_adapters(trainer)
        return self._adapters_cache

    def _runner(self, trainer: Any) -> TrainerRunner:
        from cotap.env.token_stream import MMTokenStream

        generate, limits = self._adapters(trainer)
        return TrainerRunner(generate, trainer.tokenizer, MMTokenStream(trainer.processor, enable_thinking=False), self._tool_cache(), limits, workers=self.cfg.gate_workers)

    def _valset(self) -> List[Dict[str, Any]]:
        if self._valset_cache is None:
            self._valset_cache = GATE.load_valset(self.cfg.data_dir / "valset.jsonl", self._tool_cache())
        return self._valset_cache

    def _tool_optimizer(self) -> Any:
        if self._tool_opt is None:
            from cotap.optim import tool_optimizer as HO

            self._tool_opt = HO.ToolOptimizer(self.dir / "tool_optimizer", self.train_questions, llm_call=self.llm_call)
        return self._tool_opt

    def _state(self, lib_dir: Path) -> Dict[str, Any]:
        from cotap.optim import tool_optimizer as HO

        return HO.state_from_library(lib_dir)

    def _pilot_adapters(self, trainer: Any) -> Tuple[Callable[..., Any], policy_io.Limits]:
        """(generate with log-probs, limits): one LLM client / event-loop thread for the pilot stage."""
        if self._pilot_cache is None:
            self._pilot_cache = (policy_io.make_generate_lp(trainer, policy_io.AsyncRunner()), policy_io.limits_from_trainer(trainer))
        return self._pilot_cache

    def _tq_io(self) -> Tuple[Any, Callable[[List[Dict[str, Any]]], Any]]:
        """(the TransferQueue module, list-of-dict -> TensorDict) for the pilot rows."""
        from verl.utils.tensordict_utils import list_of_dict_to_tensordict

        return RA._tq(), list_of_dict_to_tensordict

    # ---- communication
    def _communication(self) -> comm_mod.Communication:
        if self._comm is None:
            cfg = self.cfg
            call = self.session_call
            if call is None:
                from cotap.optim import llm as LLM

                call = lambda system, user, tag, resume, **kw: LLM.call_session(system, user, tag, resume, **kw)       # noqa: E731
                limits = True                                      # the real API: every call under a hard timeout and the protocol's deadline
            else:
                limits = False
            led = ledger_mod.Ledger(lambda s: self.step_rows[s - 1], lambda s: self._logs.get(s) or self.read_log(s), cfg.evidence, trajectory_dir(cfg),
                                    ledger_mod.CardLines(self.dir / "card_lines.json"), rollouts=cfg.rollouts)
            self._comm = comm_mod.Communication(led, self.dir / "communication", call, cfg.batch, cfg.rollouts, limits=limits,
                                                pilot={"per_q": cfg.pilot_max_per_question, "per_step": cfg.pilot_max_per_step, "expand": cfg.pilot_expand})
        return self._comm

    def _communicate(self, step: int, rows: Sequence[Mapping[str, Any]], library_before: str, log: Dict[str, Any], fail: Callable[[str, BaseException], None],
                     state: Optional[Mapping[str, Any]] = None) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """The joint protocol of the two optimizers for this step -> (pilot instructions, payload for ``ToolOptimizer.start``): {"overview", "taught", "decide"}.
        A failed communication yields no instructions and a decision without operations."""
        comm = self._communication()
        comm.gen_tasks = {n: str(g.get("task")) for n, g in ((state or {}).get("generated") or {}).items()}
        comm.ledger.add_step(step, rows)
        comm.ledger.load_history(step - 1)
        overview = comm.overview(step)
        log_c: Dict[str, Any] = {"mode": "joint", "dir": str(comm.step_dir(step)), "coverage": comm.ledger.coverage(step)}
        joint_st: Optional[Dict[str, Any]] = None
        try:
            joint_st = comm.joint(step, library_before, deadline=time.time() + float(self.cfg.tool_opt_deadline_s))
            log_c.update(plan=comm_mod.make_plan(joint_st, joint_st["queries_used"]), queries=comm_mod.query_log(joint_st["queries"]), card_lines=joint_st["card_lines"],
                         failures=joint_st["failures"], calls=joint_st["calls"], wall_minutes=joint_st["wall_minutes"])
        except Exception as exc:    # noqa: BLE001
            fail("communication", exc)
            joint_st = None
            log_c["error"] = f"{type(exc).__name__}: {exc}"[:300]
        taught: Dict[str, List[str]] = {}
        instructions: List[Dict[str, Any]] = []
        if joint_st is not None:
            taught = comm.taught(comm.model_ops(joint_st), step)
            instructions = comm.pilots(joint_st, step)
            log_c["pilot_trim"] = list(comm.pilot_trim_log)
        decision = comm.harness_decision(joint_st, step) if joint_st is not None else dict(NO_DECISION)
        log["communication"] = log_c
        return instructions, {"overview": overview, "taught": taught, "deadline": None, "cancel": None, "decide": lambda: decision}      # deadline / cancel are filled in by _start_tool_optimizer

    # ---- step t: on_sample_end
    def on_step(self, trainer: Any, step: int, replicas: Any) -> Dict[str, Any]:
        if not self._synced:
            self.sync(step)
        t0 = time.time()
        PILOT.clear()                                     # pilot rows of an earlier step can never reach this step's batch
        log: Dict[str, Any] = {"step": step, "timings": {}, "errors": []}
        self._logs[step] = log
        sleep_error: List[BaseException] = []

        def fail(part: str, exc: BaseException) -> None:
            log["errors"].append({"part": part, "error": f"{type(exc).__name__}: {exc}"[:400], "trace": traceback.format_exc()[-1500:]})

        rows = self.trajectories(step)                    # read before the validation: the step's own training records (validation records have ``training`` false)
        train_mean = mean_training_reward(rows)
        log["train_mean_reward"], log["train_rollouts"] = train_mean, len(rows)          # the normal rollouts of this step (pilot answers not included)
        log["train_mean_reward_with_pilots"], log["train_rows_with_pilots"] = train_mean, len(rows)   # the whole training batch; _pilot_stage adds the injected pilot answers
        print("[cotap] step %d: training mean reward %s over %d rollouts" % (step, "n/a" if train_mean is None else f"{train_mean:.4f}", len(rows)), flush=True)
        if self.curve().due(step):
            # validation with the weights of this moment (after step - 1 updates, the update of this step has not run), before any other work of the step.  The curve wakes the
            # replicas and puts them to sleep again; it reads and writes nothing of the training side, and missing answers stop the run.
            log["validation"] = [{k: l[k] for k in ("n", "strict_exact", "mean_tool_calls")} for l in self.curve().run(trainer, step, replicas, train_mean_reward=train_mean)]
            log["timings"]["validation_s"] = round(time.time() - t0, 2)
        if self._started is not None:                     # the boundary hook of the previous step did not run: its thread must end before a new one starts
            try:
                self._wait_tool_optimizer(self._tool_optimizer(), 60)
                if self._tool_optimizer().abandon():      # a thread that is still alive is abandoned (it commits nothing); this step starts fresh
                    log["harness_abandoned"] = self._started
            except Exception as exc:    # noqa: BLE001
                fail("harness_stale", exc)
            log["stale_harness_step"], self._started = self._started, None

        # 1. rollouts, the replay kit pinned to the library the rollouts ran in (nothing switches ``current`` before the boundary hook), and the replay of all usable rollouts
        ts = time.time()
        lib_dir = self.store.current()
        log["library_before"] = lib_dir.name
        log["rollouts"] = {"records": len(rows)}
        rollouts: List[RA.Rollout] = []
        kit = None
        try:
            kit = self._kit(trainer, lib_dir)
            rollouts = self._rollouts(trainer, step, rows)
            log["rollouts"].update(tokens=len(rollouts), with_problems=sum(1 for r in rollouts if r.seg_problems))
            log["rollouts"]["replay"] = kit.replay_all(rollouts)          # a token mismatch makes a rollout unusable
        except Exception as exc:    # noqa: BLE001
            fail("rollouts", exc)
        state: Dict[str, Any] = {}
        try:
            state = self._state(lib_dir)
        except Exception as exc:    # noqa: BLE001
            fail("library_state", exc)
        log["timings"]["rollouts_s"] = round(time.time() - ts, 2)
        # 2. communication
        ts = time.time()
        instructions: List[Dict[str, Any]] = []
        payload: Optional[Dict[str, Any]] = None
        try:
            instructions, payload = self._communicate(step, rows, log["library_before"], log, fail, state)
        except Exception as exc:    # noqa: BLE001
            fail("communication", exc)
        log["timings"]["negotiation_s"] = round(time.time() - ts, 2)
        # 3. tool optimizer thread, 4. pilot answers (replicas awake, pre-update weights), replicas asleep
        woke = False
        try:
            self._start_tool_optimizer(step, state, log, fail, payload)
            log["pilots"] = {"instructions": instructions, "trim": (log.get("communication") or {}).get("pilot_trim", [])}
            if instructions and rollouts and kit is not None:
                woke = True                                # from here on the replicas are put to sleep in ``finally`` whatever happens
                replicas.wake()
                ts = time.time()
                self._pilot_stage(trainer, step, rollouts, kit, instructions, log, fail)
                log["timings"]["pilot_s"] = round(time.time() - ts, 2)
        except Exception as exc:    # noqa: BLE001
            fail("policy_side", exc)
            if self._started != step:
                self._start_tool_optimizer(step, state, log, fail, payload)
        finally:
            if woke:
                try:
                    replicas.sleep()
                except BaseException as exc:    # noqa: BLE001
                    fail("replicas_sleep", exc)
                    sleep_error.append(exc)
        streak_error = self._pilot_check(step, log)
        log["timings"]["hook_s"] = round(time.time() - t0, 2)
        self.write_log(step, log)
        if sleep_error:                                   # never go on to the update with the replicas awake
            raise RuntimeError(f"cotap: the rollout replicas could not be put to sleep at step {step}: {sleep_error[0]!r}") from sleep_error[0]
        if streak_error:                                  # the log is written, the replicas sleep; training stops before this step's update
            raise RuntimeError(streak_error)
        return log

    # ---- pilot rollouts
    def _pilot_stage(self, trainer: Any, step: int, rollouts: Sequence[RA.Rollout], kit: Any, instrs: Sequence[Mapping[str, Any]], log: Dict[str, Any], fail: Callable[[str, BaseException], None]) -> None:
        """Generate the pilot answers of the step's instructions, put their rows into the TransferQueue and hand the keys / tags to the trainer wrapper (``pilot.set_pending``).
        Any failure leaves the step without pilots (logged); rows already put are cleared again, so nothing orphaned stays in the partition.  The step log's ``pilots`` gets
        samples, drops, statistics and the trajectory file."""
        cfg = self.cfg
        rec: Dict[str, Any] = log.setdefault("pilots", {})
        keys: List[str] = []
        pid = RA.TRAIN_PARTITION
        tq = None
        try:
            gen, limits = self._pilot_adapters(trainer)
            samples, drops, gstats = PILOT.generate_pilots(kit, rollouts, instrs, gen, limits, request_timeout_s=cfg.pilot_request_timeout_s, stage_deadline_s=cfg.pilot_stage_deadline_s,
                                                           qid_order=self.step_rows[step - 1], per_question=cfg.pilot_max_per_question, per_step=cfg.pilot_max_per_step,
                                                           no_mention=cfg.pilot_no_mention, echo_mask=cfg.pilot_echo_mask, expand=cfg.pilot_expand)
            injected: List[PILOT.PilotSample] = []
            if samples:
                tq, to_td = self._tq_io()
                pid, nkeys, ntags = RA.step_keys(None, step, RA.TRAIN_PARTITION, tq)
                keys, tags, injected, failed = PILOT.inject(samples, step=step, partition_id=pid, tq=tq, to_tensordict=to_td, keys_of_step=nkeys, tags_of=dict(zip(nkeys, ntags)),
                                                            processor=getattr(trainer, "processor", None))
                drops = list(drops) + failed
                if keys:
                    PILOT.set_pending(step, keys, tags, {"samples": len(keys)})
            rec.update(stats=PILOT.step_stats(injected, rollouts, drops, gstats), drops=drops, keys=keys, injected=len(keys),
                       samples=[{"key": k, "instruction": s_.instr["id"], "op": s_.op, "qid": s_.qid, "session_id": s_.session_id, "score": s_.score, "generated_tokens": s_.n_generated,
                                 "response_tokens": len(s_.response_ids), "prompt_tokens": len(s_.prompt_ids)} for k, s_ in zip(keys, injected)])
            if injected:
                rec["trajectory_file"] = str(PILOT.write_trajectories(cfg.run_dir, step, injected))
                n0, m0 = int(log.get("train_rollouts") or 0), log.get("train_mean_reward")
                if m0 is not None and n0:                          # the mean reward of the whole training batch = normal rollouts + the injected pilot answers (their score is their reward)
                    tot = m0 * n0 + sum(float(s_.score) for s_ in injected)
                    log["train_mean_reward_with_pilots"], log["train_rows_with_pilots"] = round(tot / (n0 + len(injected)), 6), n0 + len(injected)
                    print(f"[cotap] step {step}: training mean reward with the {len(injected)} pilot answers {log['train_mean_reward_with_pilots']:.4f} over {n0 + len(injected)} rows", flush=True)
            print(f"[pilot] step {step}: {len(keys)} pilot answers injected from {len(instrs)} instructions ({rec['stats']['by_operator']}); dropped {len(drops)}; {gstats.get('seconds')} s", flush=True)
        except Exception as exc:    # noqa: BLE001
            fail("pilot_stage", exc)
            PILOT.clear()
            if keys and tq is not None:
                try:
                    tq.kv_clear(keys=keys, partition_id=pid)
                except Exception as exc2:    # noqa: BLE001
                    fail("pilot_clear", exc2)
            rec["error"] = f"{type(exc).__name__}: {exc}"[:300]
            rec["injected"] = 0                                    # rolled back: nothing of this step's pilots reached training, so no statistics, key or sample of them may stay (``_pilot_check`` reads them)
            rec["keys"], rec["samples"] = [], []
            rec["rolled_back_stats"] = rec.pop("stats", None)
            rec.pop("trajectory_file", None)
            log["train_mean_reward_with_pilots"], log["train_rows_with_pilots"] = log.get("train_mean_reward"), log.get("train_rollouts")   # no pilot reached training

    def _pilot_check(self, step: int, log: Dict[str, Any]) -> Optional[str]:
        """Pilots of a step that did not reach training are dropped without replacement.  A step in which more than half of the selected pilots (the sum of k of the instructions that
        stayed after the budgets) were not injected is abnormal (``pilots.abnormal`` in the step log); ``ABNORMAL_LIMIT`` such steps in a row stop the training with a clear message
        (returned, raised by the caller after the log is written).  A step in which the optimizers selected 0 pilots is not abnormal and ends the streak."""
        rec = log.setdefault("pilots", {})
        selected = sum(int(i.get("k") or 0) for i in rec.get("instructions") or [])
        injected_all = int(rec.get("injected") or 0)
        by_kind = ((rec.get("stats") or {}).get("by_kind") or {})
        injected = min(injected_all, int(by_kind["base"]["count"])) if by_kind.get("base") else injected_all          # like with like: the selected k are base pilots, so only the base pilots that reached training count; the expansion is reported apart
        rec["selected"], rec["injected"] = selected, injected_all
        rec["injected_base"], rec["injected_expanded"] = injected, injected_all - injected
        rec["abnormal"] = bool(selected > 0 and 2 * (selected - injected) > selected)
        self._abnormal_streak = self._abnormal_streak + 1 if rec["abnormal"] else 0
        rec["abnormal_streak"] = self._abnormal_streak
        if rec["abnormal"]:
            print(f"[pilot] step {step}: ABNORMAL: {selected - injected} of the {selected} selected pilots did not reach training (streak {self._abnormal_streak} of {self.ABNORMAL_LIMIT})", flush=True)
        if self._abnormal_streak >= self.ABNORMAL_LIMIT:
            return (f"cotap: pilot rollouts: {self._abnormal_streak} steps in a row (up to step {step}) in which more than half of the selected pilots did not reach training "
                    f"(this step {injected} of {selected} base pilots); stopping the training -- see the 'pilots' entries (drops, errors) of the last step logs")
        return None

    # ---- tool optimizer thread
    def _start_tool_optimizer(self, step: int, state: Mapping[str, Any], log: Dict[str, Any], fail: Callable[[str, BaseException], None],
                              payload: Optional[Mapping[str, Any]] = None) -> None:
        try:
            h = self._tool_optimizer()
            if self._reset_tool_opt:
                h.reset()
                self._reset_tool_opt = False
            th = getattr(h, "_thread", None)
            if th is not None and th.is_alive():
                h.abandon()                                # detect, abandon (cancel token: it commits nothing), start fresh
                log["harness_abandoned"] = True
                th = None
            if th is not None and th.is_alive():          # an earlier step's thread outlived the boundary timeout: this step has no tool-optimizer part
                log["harness_busy"] = True
                fail("harness_busy", RuntimeError("the tool optimizer thread of an earlier step is still running"))
                return
            joint = dict(payload) if payload else {"overview": "", "taught": {}, "decide": lambda: dict(NO_DECISION)}
            joint["deadline"] = time.time() + float(self.cfg.tool_opt_deadline_s)          # one deadline for the step's communication and design, below the boundary wait
            joint["cancel"] = threading.Event()
            h.start(step, state, joint)
            self._started = step
        except Exception as exc:    # noqa: BLE001
            fail("harness_start", exc)

    @staticmethod
    def _wait_tool_optimizer(h: Any, timeout_s: float) -> Tuple[Any, bool]:
        """-> (result or None, timed_out).  On timeout the thread is left to finish by itself (daemon) and its result is dropped."""
        th = getattr(h, "_thread", None)
        if th is not None and timeout_s:
            th.join(timeout_s)
            if th.is_alive():
                return None, True
        return h.wait(), False

    # ---- the step boundary: on_step_end
    def on_step_end(self, trainer: Any, step: int, replicas: Any) -> Dict[str, Any]:
        """After the update's weights are on the replicas: wait for the tool optimizer (at most ``boundary_wait_s``), gate its candidates on the updated model, adopt, switch ``lib/current``."""
        t0 = time.time()
        log = self._logs.get(step) or self.read_log(step) or {"step": step, "timings": {}, "errors": []}
        self._logs[step] = log
        errors = log.setdefault("errors", [])
        sleep_error: List[BaseException] = []

        def fail(part: str, exc: BaseException) -> None:
            errors.append({"part": part, "error": f"{type(exc).__name__}: {exc}"[:400], "trace": traceback.format_exc()[-1500:]})

        result = None
        timed_out = False
        try:
            if self._started == step:
                result, timed_out = self._wait_tool_optimizer(self._tool_optimizer(), self.cfg.boundary_wait_s)
                if result is not None and getattr(result, "step", step) != step:        # a result of another step is never gated
                    fail("harness_wrong_step", RuntimeError(f"the tool optimizer result is of step {getattr(result, 'step', None)}, not {step}: dropped"))
                    result = None
            self._started = None
        except Exception as exc:    # noqa: BLE001
            fail("harness_wait", exc)
        h_rec = dict(result.record) if result is not None else {}
        h_rec["wait_s"] = getattr(result, "wait_s", 0.0) if result is not None else round(time.time() - t0, 1)
        if timed_out:
            try:
                self._tool_optimizer().abandon()           # the thread keeps no authority: its remaining calls return nothing and it commits nothing
            except Exception as exc:    # noqa: BLE001
                fail("harness_abandon", exc)
            h_rec["timed_out"] = f"no result after {self.cfg.boundary_wait_s} s: this step's tool candidates are skipped"
            fail("harness_timeout", TimeoutError(h_rec["timed_out"]))
            self._started = None
        log["harness"] = h_rec
        for k in ("postponed_carried", "postponed_dropped", "postponed_new"):
            if k in h_rec:
                log.setdefault("harness_plan", {})[k] = h_rec[k]
        cands = list(result.candidates) if result is not None else []
        gate_log: Dict[str, Any] = {"candidates": len(cands), "outcomes": []}
        outcomes: List[Dict[str, Any]] = []
        if not cands:
            gate_log["skipped"] = "timeout" if timed_out else "no candidates"
        else:
            was_awake = bool(getattr(replicas, "awake", True))
            try:
                if not was_awake:
                    replicas.wake()                                   # the sync trainer leaves them awake; if a caller put them to sleep, wake and sleep them again
                runner = self._runner(trainer)
                base = self.store.current()
                actions = [{**c.action, "target": c.target} for c in cands]
                n_s = max(1, int(self.cfg.gate_samples))
                g = GATE.gate_actions(actions, self.store, base, self._valset(), run_pairs=runner.run_jobs, cache=self._tool_cache(),
                                      n_samples=n_s, temperature=GATE.TEMPERATURE if n_s > 1 else 0.0, step=step)      # n = 1: one greedy answer
                gate_log["episode_stats"] = runner.last_stats
                for c, r in zip(cands, g["results"]):
                    a = r.get("action") or c.action
                    outcomes.append({"id": c.id, "adopted": bool(r.get("adopt")), "per_type": r.get("per_type") or {}, "target": c.target, "name": a.get("name") or a.get("tool"),
                                     "reason": r.get("reason"), "summary": c.summary})
                    gate_log["outcomes"].append({**GATE.optimizer_report(r), "id": c.id, "candidate": r.get("candidate"), "affected": r.get("affected"),
                                                 "seconds": r.get("seconds"), "diff": r.get("diff")})
                if g["adopted"]:
                    library_versions.adopt(self.store, g["final"])    # the switch: step t+1's rollouts use the new library
                gate_log["adopted"] = list(g["adopted"])
            except Exception as exc:    # noqa: BLE001
                fail("gate", exc)
            finally:
                if not was_awake:
                    try:
                        replicas.sleep()
                    except BaseException as exc:    # noqa: BLE001
                        fail("replicas_sleep", exc)
                        sleep_error.append(exc)
        try:
            if result is not None:
                h = self._tool_optimizer()
                h_rec["report"] = h.report(result, outcomes)
        except Exception as exc:    # noqa: BLE001
            fail("harness_record", exc)
        log["gate"] = gate_log
        val_error: Optional[BaseException] = None
        if self.curve().due_final(step):
            # validation after the last update: the weights are on the replicas (awake), nothing follows this boundary (recorded as step + 1, updates_before = steps)
            try:
                tv = time.time()
                log["validation_final"] = [{k: l[k] for k in ("n", "strict_exact", "mean_tool_calls")} for l in self.curve().run(trainer, step, replicas, final=True)]
                log["timings"]["validation_final_s"] = round(time.time() - tv, 2)
            except Exception as exc:    # noqa: BLE001
                fail("validation_final", exc)
                val_error = exc
        pr = log.setdefault("pilots", {})                 # what the trainer wrappers did with the step's pilot rows: batch size, optimizer steps (exactly 1), loss statistics
        pr["update"] = PILOT.last_stats(step)
        pilot_missing = pr["update"] is None
        if pilot_missing:
            fail("pilot_update_stats", RuntimeError("the trainer recorded no pilot statistics for this step: the pilot trainer wrappers (cotap/train/pilot_hook.py) did not run"))
        else:
            print(f"[pilot] step {step} summary: injected {pr.get('injected', 0)}; update {pr['update']}; generation {((pr.get('stats') or {}).get('generation'))}; "
                  f"by operator {((pr.get('stats') or {}).get('by_operator'))}", flush=True)
        log["library_after"] = self.store.current().name
        log["timings"]["boundary_s"] = round(time.time() - t0, 2)
        self.write_log(step, log)
        if sleep_error:
            raise RuntimeError(f"cotap: the rollout replicas could not be put to sleep at the boundary of step {step}: {sleep_error[0]!r}") from sleep_error[0]
        if val_error is not None:
            raise RuntimeError(f"cotap: the validation after the last update (step {step}) failed: {val_error!r}") from val_error
        if pilot_missing:
            raise RuntimeError(f"cotap: step {step} ran without the pilot trainer wrappers (no optimizer-step check): stopping")
        return log
