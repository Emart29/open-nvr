# gpu-jobs

Not OpenNVR code: the queue between the planning session and the GPU box
used to train the aerial detector. `runner.py` on the box runs each
`jobs/*.sh` once and pushes `results/<job>/` back (see its docstring).
Setup: `setup.sh`. Nothing here is merged into main.
