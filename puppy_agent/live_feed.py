"""Live camera feed for the robot's VLM: frames stream at a fixed rate and the VLM keeps analysing the newest one.

Instead of stopping for a snapshot and asking one yes/no question, the robot keeps moving while:
  - the camera produces a frame every 1/feed_hz s of robot time (feed_hz >= 1), each one published to the
    VLM server's live view;
  - whenever the VLM is free it takes the newest frame and answers a whole set of questions about it in
    one call (frame_questions): open questions in words (what is in view, which objects, where the target
    is) and closed ones scored as probabilities (is the target visible, which side, is it close, is the way
    blocked, which action from the closed menu);
  - each analysis is released to the executor only once the robot's clock has passed
    frame time + onboard latency, so a slow onboard computer still shows up as stale answers.

Open answers are for logs, the live view and people. They are never parsed to move the robot: the executor
acts only on closed answers, validated against the menu (selector.py).

mode="async": the VLM call runs on a worker thread and the simulation keeps stepping meanwhile (live in
wall-clock time as well). If the VLM answers later in robot time than its onboard latency allows (the
simulation ran faster than the model), the analysis is released when it arrives and counted in
stats()["late"]. mode="lockstep": the simulation waits for each answer, so robot-time timing is exact.
"""
import math
import statistics
from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field

from .selector import DESCRIPTIONS

# Prompts shared with vlm_server/smolvlm.py (QUESTION, NEAR_QUESTION, CROPS; kept equal by a unit test),
# so the calibrated thresholds (run_prototype.py THRESHOLDS) apply to the live answers too.
VISIBLE_Q = "Is there {phrase} in this image? Answer with yes or no."
NEAR_Q = "Is {phrase} close to the camera, taking up a large part of the image? Answer with yes or no."
BLOCKED_Q = "Is there an obstacle right in front of the camera, blocking the way forward? Answer with yes or no."
SCENE_Q = "Describe this image in one sentence."
OBJECTS_Q = "What objects are in this image? Name each one with its colour."
TARGET_Q = "Describe where {phrase} is in this image."
ACTION_Q = ("You steer a small four-legged robot. Its task: {instruction}. Its target is {phrase}.\n"
            "Last actions: {history}.\nPossible actions:\n{menu}\nWhich action should it take? "
            "Answer with one action name.")
CROPS = {"left": (0.0, 0.45), "center": (0.275, 0.725), "right": (0.55, 1.0)}
OPEN_IDS = ("scene", "objects", "target")


def frame_questions(phrase, instruction, history=(), open_tokens=32):
    """The questions asked about every analysed frame (server format: vlm_server/smolvlm.py validate_questions)."""
    menu = "\n".join(f"{name} - {meaning}" for name, meaning in DESCRIPTIONS.items())
    history = ", ".join(list(history)[-4:]) or "none"
    questions = [
        {"id": "scene", "kind": "open", "text": SCENE_Q, "max_tokens": open_tokens},
        {"id": "objects", "kind": "open", "text": OBJECTS_Q, "max_tokens": open_tokens},
        {"id": "target", "kind": "open", "text": TARGET_Q.format(phrase=phrase), "max_tokens": open_tokens},
        {"id": "visible", "kind": "yesno", "text": VISIBLE_Q.format(phrase=phrase)},
        {"id": "near", "kind": "yesno", "text": NEAR_Q.format(phrase=phrase)},
        {"id": "blocked", "kind": "yesno", "text": BLOCKED_Q},
    ]
    questions += [{"id": f"where_{side}", "kind": "yesno", "text": VISIBLE_Q.format(phrase=phrase), "crop": list(crop)}
                  for side, crop in CROPS.items()]
    questions.append({"id": "action", "kind": "choice", "options": list(DESCRIPTIONS), "after": "target",
                      "text": ACTION_Q.format(instruction=instruction, phrase=phrase, history=history, menu=menu)})
    return questions


@dataclass
class FrameAnalysis:
    """Every answer about one frame, raw (`answers`) and interpreted with the robot's thresholds."""
    source: str  # "vlm" or "perception"
    latency_s: float  # onboard latency of the whole question set
    answers: dict  # question id -> {"answer": ..., "p_yes" | "scores": ...}
    visible: bool = False
    visible_p: float = 0.0
    where: str = "none"  # "left", "center", "right" or "none"
    near: bool = False
    blocked: bool = False
    action: str = ""  # untrusted: validated by the executor
    action_scores: dict = None
    scene: str = ""
    objects: str = ""
    target: str = ""
    detail: str = ""
    frame_id: int = 0
    frame_t: float = 0.0  # robot time the frame was taken
    age_s: float = 0.0  # robot time from frame to release
    late_s: float = 0.0  # how much later than its onboard latency the answer arrived (async mode)
    image: object = field(default=None, repr=False)  # the analysed frame
    trigger: str = "fixed"
    trigger_t: float = 0.0
    response_s: float = 0.0

    @property
    def confidence(self):
        return (self.action_scores or {}).get(self.action, 0.0)

    def summary(self):
        """Closed answers in one line, for logs."""
        return (f"action={self.action} visible={'yes' if self.visible else 'no'}({self.visible_p:.2f}) "
                f"where={self.where} near={'yes' if self.near else 'no'} blocked={'yes' if self.blocked else 'no'}")


def interpret(answers, source, latency_s, visible_threshold=0.5, near_threshold=0.5, blocked_threshold=0.5,
              where_threshold=None, detail=""):
    """FrameAnalysis from raw answers. Missing answers count as "no" / "none"."""
    where_threshold = visible_threshold if where_threshold is None else where_threshold

    def p(qid):
        return float(answers.get(qid, {}).get("p_yes", 0.0))

    crops = {side: p(f"where_{side}") for side in CROPS}
    best = max(crops, key=crops.get)
    action = answers.get("action", {})
    return FrameAnalysis(
        source, latency_s, answers, visible=p("visible") >= visible_threshold, visible_p=p("visible"),
        where=best if crops[best] >= where_threshold else "none", near=p("near") >= near_threshold,
        blocked=p("blocked") >= blocked_threshold, action=str(action.get("answer", "")),
        action_scores={str(k): float(v) for k, v in action.get("scores", {}).items()},
        **{qid: str(answers.get(qid, {}).get("answer", "")) for qid in OPEN_IDS}, detail=detail)


class LiveFeed:
    def __init__(self, camera, now, analyze, questions, publish=None, feed_hz=2.0, mode="async",
                 charge_latency=True, inference_mode="fixed", pose=None, heartbeat_s=1.5,
                 min_interval_s=.2, image_threshold=8/255, move_threshold_m=.15,
                 turn_threshold_rad=math.radians(12)):
        """camera() -> RGB frame; now() -> robot time; analyze(image, questions) -> FrameAnalysis (blocking);
        questions() -> the question list for the next analysis; publish(image, frame_id, t) streams a frame
        to the live view (optional, best effort: frames are dropped while the previous one is still sending)."""
        if not math.isfinite(feed_hz) or feed_hz < 1.0:
            raise ValueError(f"feed_hz must be at least 1 Hz, got {feed_hz}")
        if mode not in ("async", "lockstep"):
            raise ValueError(f"mode must be 'async' or 'lockstep', got {mode!r}")
        if inference_mode not in ("fixed","event"):
            raise ValueError("inference_mode must be fixed or event")
        if not (0 < min_interval_s <= heartbeat_s and 0 < image_threshold <= 1
                and 0 < move_threshold_m and 0 < turn_threshold_rad <= math.pi):
            raise ValueError("Invalid event thresholds or heartbeat")
        self.inference_mode, self.pose = inference_mode, pose
        self.heartbeat_s, self.min_interval_s = heartbeat_s, min_interval_s
        self.image_threshold, self.move_threshold_m, self.turn_threshold_rad = image_threshold, move_threshold_m, turn_threshold_rad
        self._reference_image = self._reference_pose = None
        self._last_submit_t = -math.inf
        self._forced = None
        self._event_pending = None
        self._pending_trigger = None
        self.triggers, self.response_times, self.ages = Counter(), [], []
        self.camera, self.now, self.analyze, self.questions, self.publish = camera, now, analyze, questions, publish
        self.period, self.mode, self.charge_latency = 1.0 / feed_hz, mode, charge_latency
        self._worker = ThreadPoolExecutor(1, "vlm-ask") if mode == "async" else None
        self._sender = ThreadPoolExecutor(1, "vlm-feed") if publish else None
        self._sending = None
        self._next_frame_t = None
        self._latest = None  # (frame_id, t, image)
        self._pending = None  # [frame_id, frame_t, image, future, last robot time it was seen unfinished]
        self._last_submitted = 0
        self.frames, self.analyses, self.late, self.latencies = 0, 0, 0, []
        self.started_at = now()

    def tick(self):
        """Call once per control tick. Captures a frame when one is due, keeps the VLM busy on the newest
        frame, and returns a FrameAnalysis when one is released (else None)."""
        t = self.now()
        if self._next_frame_t is None or t >= self._next_frame_t - 1e-9:
            self._capture(t)
        released = self._release(t)
        if (self._pending is None and self._latest and self._latest[0] > self._last_submitted
                and (self.inference_mode == "fixed" or self._event_pending is not None)):
            self._submit()
            if released is None:
                released = self._release(t, just_submitted=True)  # lockstep, no latency charge: available at once
        return released

    def _capture(self, t):
        image = self.camera()
        self.frames += 1
        self._latest = (self.frames, t, image)
        if self.inference_mode == "event":
            reason = self._event_reason(t,image)
            if reason is not None and (self._event_pending is None or self._forced is not None):
                self._event_pending = (reason, self._forced[1] if self._forced else t)
        self._next_frame_t = t + self.period if self._next_frame_t is None else self._next_frame_t + self.period
        if self._next_frame_t <= t:
            self._next_frame_t = t + self.period  # fell behind (long tick): don't burst
        if self._sender and (self._sending is None or self._sending.done()):
            self._sending = self._sender.submit(self.publish, image, self.frames, t)

    def _submit(self):
        frame_id, frame_t, image = self._latest
        if self.inference_mode == "event":
            if frame_t-self._last_submit_t < self.min_interval_s-1e-9:
                return
            if self._forced and frame_t < self._forced[1]-1e-9:
                return
            self._pending_trigger = self._event_pending
            self._event_pending = None
            self._forced = None
            self._reference_image = self._fingerprint(image)
            self._reference_pose = self._pose_tuple()
        else:
            self._pending_trigger = ("fixed",frame_t)
        self._last_submit_t = frame_t
        self.triggers[self._pending_trigger[0]] += 1
        questions = self.questions()
        if self._worker:
            future = self._worker.submit(self.analyze, image, questions)
        else:
            future = Future()
            future.set_result(self.analyze(image, questions))
        self._pending = [frame_id, frame_t, image, future, None]
        self._last_submitted = frame_id

    def request(self, reason="confirmation", newer_than=None):
        """Require a fresh observation. Busy inference is not preempted; requests coalesce."""
        if self.inference_mode != "event":
            return
        t = self.now() if newer_than is None else newer_than
        self._forced = (reason,t)
        self._event_pending = (reason,t)
        self._next_frame_t = self.now()

    def _pose_tuple(self):
        if self.pose is None:
            return None
        pose = self.pose()
        return (pose.x,pose.y,pose.yaw)

    @staticmethod
    def _fingerprint(image):
        import numpy as np
        data = np.asarray(image,dtype=np.float32)
        if data.ndim >= 2:
            data = data[::max(1,data.shape[0]//24),::max(1,data.shape[1]//24)]
        if data.ndim == 3:
            data = data[:,:,:3].mean(axis=2)
        return data.copy()/255

    def _event_reason(self,t,image):
        if self._forced is not None:
            return self._forced[0]
        if self._reference_image is None:
            return "task_start"
        pose = self._pose_tuple()
        if pose is not None and self._reference_pose is not None:
            x,y,yaw = self._reference_pose
            if math.hypot(pose[0]-x,pose[1]-y) >= self.move_threshold_m:
                return "translation"
            if abs(math.remainder(pose[2]-yaw,2*math.pi)) >= self.turn_threshold_rad:
                return "rotation"
        sample = self._fingerprint(image)
        if sample.shape != self._reference_image.shape:
            return "scene_change"
        import numpy as np
        if float(np.abs(sample-self._reference_image).mean()) >= self.image_threshold:
            return "scene_change"
        if t-self._last_submit_t >= self.heartbeat_s-1e-9:
            return "heartbeat"
        return None

    def _release(self, t, just_submitted=False):
        if self._pending is None:
            return None
        if not self._pending[3].done():
            if not just_submitted:
                self._pending[4] = t
            return None
        frame_id, frame_t, image, future, unfinished_t = self._pending
        analysis = future.result()  # re-raises a failed request
        ready_t = frame_t + (analysis.latency_s if self.charge_latency else 0.0)
        if t < ready_t - 1e-9:
            return None  # the onboard computer would still be thinking
        self._pending = None
        analysis.frame_id, analysis.frame_t, analysis.image = frame_id, frame_t, image
        analysis.age_s = t - frame_t
        analysis.trigger, analysis.trigger_t = self._pending_trigger
        analysis.response_s = max(0,t-analysis.trigger_t)
        # late only if the answer was still missing at a tick at or after its due time
        analysis.late_s = max(0.0, unfinished_t - ready_t) if unfinished_t is not None and unfinished_t >= ready_t else 0.0
        self.analyses += 1
        self.late += unfinished_t is not None and unfinished_t >= ready_t
        self.latencies.append(analysis.latency_s)
        self.response_times.append(analysis.response_s)
        self.ages.append(analysis.age_s)
        return analysis

    def stats(self):
        """Rates in robot time over the feed's lifetime."""
        span = max(self.now() - self.started_at, 1e-9)
        def p95(values):
            return round(sorted(values)[max(0,math.ceil(len(values)*.95)-1)],3) if values else None
        return {"frames": self.frames, "analyses": self.analyses, "robot_seconds": round(span, 2),
                "inference_mode":self.inference_mode,"triggers":dict(self.triggers),
                "submitted":sum(self.triggers.values()),
                "median_frame_age_s":round(statistics.median(self.ages),3) if self.ages else None,
                "p95_frame_age_s":p95(self.ages),"p95_event_response_s":p95(self.response_times),
                "frame_hz": round(self.frames / span, 2), "analysis_hz": round(self.analyses / span, 2),
                "median_latency_s": round(statistics.median(self.latencies), 3) if self.latencies else None,
                "late": self.late}

    def close(self):
        for pool in (self._worker, self._sender):
            if pool:
                pool.shutdown(wait=True, cancel_futures=True)


@dataclass
class Rotation:
    """Accumulates |yaw change| (rad), for "have I looked all the way round?"."""
    total: float = 0.0
    _last: float = field(default=None, repr=False)

    def update(self, yaw):
        if self._last is not None:
            self.total += abs(math.remainder(yaw - self._last, 2 * math.pi))
        self._last = yaw
        return self.total

    def reset(self):
        self.total, self._last = 0.0, None
        return 0.0
