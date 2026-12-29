# Motif detector hit-rates (demo dataset, seed 7777; synthetic)

Parameters (p2p_only, ratio 0.6, 6h delay, fan>=3) were adjusted after viewing hit-rates on THIS dataset.

| population                          |   motif_hit_rate |   n |
|:------------------------------------|-----------------:|----:|
| mule accounts (all scenarios)       |             0.69 |  65 |
| ordinary customers (sample 150)     |             0.05 | 150 |
| legit decoy: group_collector        |             0.83 |  30 |
| legit decoy: busy_legit             |             0.65 |  26 |
| legit decoy: small_business         |             0.48 |  29 |
| legit decoy: legit_dormant          |             0.07 |  30 |
| mule scenario: circular_flow        |             0.9  |  10 |
| mule scenario: fan_in_collection    |             0.71 |   7 |
| mule scenario: fan_out_distribution |             0.54 |  24 |
| mule scenario: layering_chain       |             0.75 |  24 |
