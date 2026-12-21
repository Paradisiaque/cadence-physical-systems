# What transfers from the XRP nursery?

The trained policy matched **160 of 160** synthetic labels when given the teacher’s forecasts. Substituting the robot’s initial forecasts reduced agreement to **124 of 160**. All 36 additional errors involved left versus right. This is a controlled test of what the inputs reveal. The robot’s ability to choose a useful direction in a real room remains an open question.

## Reproduce the comparison

Use the repository’s [pinned dependencies](../../requirements.txt), including Cadence 0.110.1. From this folder, run `python -B compare.py` to retrain on CPU and verify [comparison.json](comparison.json). Only `python -B compare.py --generate` replaces the reference results. Both commands run offline. They use the simulator in [experiment 004](../004-xrp-mapping/sim_transfer.py) and require no robot, recordings or saved weights.

[compare.py](compare.py) uses the same [numerical check as experiment 004](../004-xrp-mapping/verify_transfer.py). Counts, categories and structure must match exactly. Floating-point comparisons allow a relative tolerance of 1e-7 or an absolute tolerance of 1e-8. The check avoids comparing checkpoint bytes across CPUs.

## Which cues does the policy use?

[Policy.train](autonomy.py) teaches stop and forward first, then interleaves turns and earlier examples. The evaluation uses seed 729 with 40 examples per action. In turn examples, the teacher assigns the label to the direction with the higher predicted range. Those predictions already reveal the intended answer.

The second condition keeps the same examples and labels and substitutes the initial range changes used by `Policy.features`. In forward, left, right and stop order these are −0.56, −0.25, −0.25 and 0 cm. The two turn predictions now tie. The greedy choice matched **44 of 80 turns**, down from **80 of 80**. Equal forecasts remove the distinguishing clue, so the original label may be impossible to infer. During operation, these estimates can change with feedback.

| Forecasts | Greedy matches | Sampled matches at 0.32 | At 0.20 | At 0.10 |
| --- | ---: | ---: | ---: | ---: |
| Teacher | 160/160 | 112/160 | 130/160 | 149/160 |
| Initial estimates | 124/160 | 85/160 | 98/160 | 113/160 |

Greedy evaluation picks the highest score. The deployed policy samples at temperature 0.32. Each table entry for sampling uses a single independent-observation batch on a fresh copy with the same random state. On the teacher’s 40 stop examples, the greedy choice matched all 40. At 0.32 the mean stop probability was **55.0%** and the sample produced **23 stops**. These examples include distances below the physical operating range. No board interlock was involved. The table measures agreement with labels and cannot estimate collision rates or select a deployment temperature.

## Which updates affect retention?

The supervised rates in `Policy.train` are 0.0001 for weights and 0.00001 for biases. Reward learning uses the [actor’s separate rates](https://github.com/muellerberndt/cadence/blob/v0.110.1/docs/reward.md#actor-rates), initially 0.1 and 0.01. The comparison [retunes both actor rates](https://github.com/muellerberndt/cadence/blob/v0.110.1/docs/tune.md#retune-the-same-life) on copies of one trained brain, keeping the bias rate at one tenth of the weight rate.

Each cell below gives greedy matches out of 160 on the original teacher examples after 22 decisions in the simulator. Each seed starts from the same trained policy. Odd seeds start closer to the front reflector. The brain’s transient state is reset before scoring.

| Actor weight rate | Seed 880 | 881 | 882 | 883 | 884 | 885 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.1 | 160 | 159 | 160 | 159 | 158 | 145 |
| 0.001 | 160 | 160 | 160 | 160 | 160 | 160 |
| 0.0001 | 160 | 160 | 160 | 160 | 160 | 160 |
| 0 | 160 | 160 | 160 | 160 | 160 | 160 |

Every rate retained all 40 greedy stops. All four settings produced the same reward and hold counts per seed, totaling 6.687 reward and 25 holds per setting. A smaller actor step preserved teacher agreement on this small test. It yielded **no measured reward improvement**. At zero the actor weights stayed fixed while other mechanisms, including effect estimates and the critic, could still change. Six simulated scenes with one policy initialization provide limited evidence. The [robot arena demo](https://github.com/muellerberndt/cadence-demos/blob/be01ee9bb02201d2bfc726439fd413389de6b84e/robot-arena/docs/brain.md#the-ring-stage) also examines retention across learning rates in a different task.

## Where to spend the next lessons

On separate disposable copies, [teaching only disagreements](https://github.com/muellerberndt/cadence/blob/v0.110.1/docs/teach.md#lessons-only-where-the-answer-differs) left weights unchanged on the 160 teacher examples. With the initial estimates, it flagged 36 disagreements and changed weights. The copies were discarded immediately because this diagnostic exposed evaluation labels. It measures the update mechanism alone.

A useful next experiment would collect states reached by the simulated policy, label recoveries from those states, and gradually reduce teacher control. [Cadence’s nursery guidance](https://github.com/muellerberndt/cadence/blob/v0.110.1/docs/teach.md#a-nursery-before-life) and the [robot arm training loop](https://github.com/muellerberndt/cadence-demos/blob/be01ee9bb02201d2bfc726439fd413389de6b84e/robot-arm/arm2/train.py#L202-L247) illustrate this approach. Give the policy only cues available from measured outcomes. Compare equal training budgets on [whole unseen scenes](https://github.com/muellerberndt/cadence/blob/v0.110.1/docs/evaluate.md#close-the-action-and-consequence-loop) and recheck earlier stop and turn skills after learning.

## Follow-up · Can a teacher correct decisions on the learner’s own path?

We tested a first pass with [nursery_recovery.py](nursery_recovery.py). Run `python -B nursery_recovery.py` from this folder to print a fresh report. The [recorded results](recovery.json) include the incomplete episode.

The teacher saw the same minimum range and relative yaw available to the policy. It labeled stop at 42 cm or less, an inward turn outside ±12°, and forward at 53 cm or more inside that fan. It skipped unresolved cases. In 12 simulated training scenes (seeds 1000–1011), the policy reached 264 observations. The teacher skipped 89. Of the 175 it labeled, 161 already agreed and 14 prompted corrective teaching. There were 120 forward, 48 right and seven left labels. No new stop example occurred. We shuffled once and taught batches of up to 16. Both evaluation arms used actor rates 0.001 and 0.0001.

On fresh seeds 1100–1111, the baseline finished all 12 scenes. The candidate failed to settle during feedback in scene 1111 after 18 completed decisions. Its residual was about 0.000919 against the 0.0003 threshold, and Cadence refused that update. On the 11 fully paired scenes, total reward rose from 31.703 to 34.853, while holds rose from 32 to 37. Both versions retained all 440 repeated greedy stop checks. Those checks reuse the same 40 examples across scenes.

**Keep the candidate in simulation.** The reward difference excludes the failed scene. More vetoes, a failed episode and unbalanced lessons give no basis for deployment. Test more recovery examples from both sides and short-range stops before drawing a conclusion.
