| Attack | Defense | Accuracy | Detection rate | False alarm rate | Attack F1 | Detection change vs clean FedAvg |
|---|---|---|---|---|---|---|
| none | fedavg | 0.7067 | 0.9390 | 0.2474 | 0.9260 | +0.0 pts |
| none | clippedavg | 0.7061 | 0.9398 | 0.2510 | 0.9258 | +0.1 pts |
| none | fedmedian | 0.7053 | 0.9383 | 0.2456 | 0.9259 | -0.1 pts |
| none | krum | 0.6973 | 0.9474 | 0.2917 | 0.9232 | +0.8 pts |
| label_flip | fedavg | 0.7177 | 0.8367 | 0.0574 | 0.9010 | -10.2 pts |
| label_flip | clippedavg | 0.7200 | 0.8633 | 0.0866 | 0.9114 | -7.6 pts |
| label_flip | fedmedian | 0.7190 | 0.9094 | 0.1622 | 0.9243 | -3.0 pts |
| label_flip | krum | 0.6980 | 0.9478 | 0.2952 | 0.9228 | +0.9 pts |
| scale | fedavg | 0.0126 | 0.9935 | 0.9990 | 0.8443 | +5.4 pts |
| scale | clippedavg | 0.6944 | 0.9428 | 0.2881 | 0.9213 | +0.4 pts |
| scale | fedmedian | 0.6980 | 0.9444 | 0.2806 | 0.9234 | +0.5 pts |
| scale | krum | 0.6980 | 0.9478 | 0.2952 | 0.9228 | +0.9 pts |
