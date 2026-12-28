"""Exact equality of every received position set without an external speed bound."""
import numpy as np
from b4511_forecast import ROOT,save


def witness():
    anchor = np.array([[.3,.5],[.7,.5]])
    still = np.tile(anchor,(13,1,1))
    turn = still.copy()
    for step in (1,2):
        angle = np.pi*step/3
        offset = .2*np.array([np.cos(angle),np.sin(angle)])
        turn[4+step] = np.stack([.5-offset,.5+offset])
    turn[7:] = anchor[::-1]
    return np.stack([still,turn])


if __name__=='__main__':
    save(dict(frame_indices=list(range(-4,9)),received=[-4,-3,-2,-1,0,3,4,5,8],
              points=witness().tolist(),exit_to_entry=[[0,1],[1,0]]),ROOT/'witness.json')
