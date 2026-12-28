"""Analytic stress example outside the calibrated dynamics, with exact measurements."""
import json
import numpy as np
from b4513_grid import ROOT,TIMES
from b4513_motion import screen,SCREENS,candidates,exit_mask
from b4513_reference import rescreen


def witness():
    radius,omega,half = .094,1.69,.004
    # Smooth absolute value with a linear angular-rate ramp from -omega to +omega.
    arc = np.where(abs(TIMES)>=half,abs(TIMES),.5*(half+TIMES**2/half))
    pos = radius*np.column_stack([np.cos(omega*arc),np.sin(omega*arc)])
    raw = np.stack([pos,-pos],axis=1)
    out = screen(raw[None])
    independent = rescreen(raw[None])[0]
    np.testing.assert_array_equal(out['cuts'],independent)
    masks = {name:int(exit_mask(candidates(out['cuts'],name),np.ones(1,bool))[0])
             for name in SCREENS}
    assert masks['clear']==3 and masks['full']==2 and masks['turn']==2
    return dict(times=TIMES.tolist(),measurements=raw.tolist(),truth='identity',faults=0,
                max_speed=radius*omega,spacing=2*radius,rate=omega,half_time=half,
                peak_slew=omega/half,acceleration_at_stop=radius*omega/half,
                screens=masks,cut_bits=out['cuts'][0].tolist())


if __name__=='__main__':
    row = witness()
    print(row['screens'])
    (ROOT/'counterexample.json').write_text(json.dumps(row,indent=2)+'\n',
                                            encoding='utf-8',newline='\n')
