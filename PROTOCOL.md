# Experimental protocol

We compress all 48 attention projections in OPT-125M at rank 214. Calibration uses WikiText-2 training blocks of 256 tokens with seeds 0, 1 and 2.

The initial 16-block search compared six damping values (0.01, 0.1, 0.3, 1, 3, 10) at zero shrinkage and six shrinkage strengths (0.1, 0.3, 0.5, 0.7, 0.9, 1) at damping 0.0001. Each family was selected by mean validation NLL on blocks 80–143. Recovery uses the settings selected on seed 0 across all seeds.

The factorial design crosses shrinkage 0 and 0.3 with damping 0.0001 and 0.3. The four-block recovery study uses low damping only. All recovery runs use training seed 0.

Earlier exploratory work inspected test blocks 0–127. The reported WikiText-2 comparisons use blocks 128–255, with 32,640 scored tokens. PTB provides a second evaluation corpus. See the [report](Model_Compression_Course_Project_Report_EN.md) for the full evaluation and recovery procedures.
