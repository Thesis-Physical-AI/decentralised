import math
import threading
import time

import numpy as np
import pytest

from puppy_agent.live_feed import FrameAnalysis, LiveFeed
from puppy_agent.navigation import Pose2D
from puppy_agent import contracts as c
from .test_live_feed import Clock, run
from .fakes import KinematicRobot
from .test_live_selector import live_executor
from .test_visual_approach import ground_truth
from .test_executor import step


def make(clock, image, calls, **kwargs):
    def analyze(frame,questions):
        calls.append(frame.copy())
        return FrameAnalysis('vlm',0,{})
    return LiveFeed(lambda:image[0],clock.now,analyze,lambda:[],mode='lockstep',
                    inference_mode='event',feed_hz=5,**kwargs)


def test_static_scene_uses_heartbeat_instead_of_every_camera_frame():
    clock,image,calls=Clock(),[np.zeros((48,48,3),dtype=np.uint8)],[]
    feed=make(clock,image,calls)
    run(feed,clock,6)
    stats=feed.stats();feed.close()
    assert stats['frames']>=29 and len(calls)==4
    assert stats['triggers']=={'task_start':1,'heartbeat':3}


def test_visual_change_requests_inference_before_the_heartbeat():
    clock,image,calls=Clock(),[np.zeros((48,48,3),dtype=np.uint8)],[]
    feed=make(clock,image,calls);run(feed,clock,.4)
    image[0][:]=255
    results=run(feed,clock,.4);feed.close()
    assert len(calls)==2
    assert any(a.trigger=='scene_change' for _,a in results)


def test_pose_events_use_distance_and_wrapped_heading():
    clock,image,calls=Clock(),[np.zeros((48,48,3),dtype=np.uint8)],[]
    pose=Pose2D(0,0,math.pi-.01)
    feed=make(clock,image,calls,pose=lambda:pose)
    run(feed,clock,.4);pose.yaw=-math.pi+.01;run(feed,clock,.4)
    assert len(calls)==1
    pose.x=.2;run(feed,clock,.4)
    pose.yaw+=.3;run(feed,clock,.4)
    stats=feed.stats();feed.close()
    assert stats['triggers']['translation']==1 and stats['triggers']['rotation']==1


def test_confirmation_forces_a_new_static_frame():
    clock,image,calls=Clock(),[np.zeros((48,48,3),dtype=np.uint8)],[]
    feed=make(clock,image,calls);run(feed,clock,.4)
    stamp=clock.now();feed.request('confirmation',stamp)
    results=run(feed,clock,.4);feed.close()
    assert len(calls)==2
    assert any(a.trigger=='confirmation' and a.frame_t>=stamp for _,a in results)


def test_busy_inference_coalesces_events_and_uses_the_latest_frame():
    clock=Clock();image=np.zeros((24,24,3),dtype=np.uint8);started=threading.Event();finish=threading.Event();calls=[]
    def analyze(frame,questions):
        calls.append(float(frame.mean()));started.set();finish.wait(2)
        return FrameAnalysis('vlm',0,{})
    feed=LiveFeed(lambda:image.copy(),clock.now,analyze,lambda:[],feed_hz=5,inference_mode='event')
    try:
        feed.tick();assert started.wait(1)
        for value in (50,100,200):
            image[:]=value;run(feed,clock,.25)
        assert len(calls)==1
        finish.set()
        for _ in range(100):
            feed.tick();clock.t+=.01;time.sleep(.002)
            if len(calls)>=2:break
        assert calls[:2]==[0,200]
    finally:
        finish.set();feed.close()


def test_event_mode_preserves_still_frame_arrival_confirmation():
    robot=KinematicRobot()
    result=live_executor(robot,ground_truth(robot),inference_mode='event',feed_hz=5).execute(
        step('movetowards',{'target':'table'}),'puppypi_1')
    assert result.status==c.SUCCEEDED,result.reason
    assert robot.vx==robot.wz==0


@pytest.mark.parametrize('mode',['events','',None])
def test_invalid_scheduler_rejected(mode):
    with pytest.raises(ValueError):
        LiveFeed(lambda:None,lambda:0,lambda *_:None,lambda:[],inference_mode=mode)
