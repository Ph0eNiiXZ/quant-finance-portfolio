#!/bin/bash
# Project 09 sensitivity runs (200 test histories each, picker retrained each time). Reported whatever happens.
cd "$(dirname "$0")"
PY=${PY:-python}
N=200
$PY run.py $N fail0      '{"fail_rate":0.0}'
$PY run.py $N fail2x     '{"fail_rate":0.04}'
$PY run.py $N moonhalf   '{"q_list":0.01,"h_moon":0.0002}'
$PY run.py $N moon2x     '{"q_list":0.04,"h_moon":0.0008}'
$PY run.py $N noisehalf  '{"growth_noise":2.0,"quality_noise":0.5}'
$PY run.py $N noise2x    '{"growth_noise":8.0,"quality_noise":2.0}'
