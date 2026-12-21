# What to borrow from Cadence for XRP

The largest opportunity is to **teach from the views the XRP actually gets**. The network already settles in milliseconds. Its teacher can currently distinguish left from right using a clue that the physical robot initially lacks.

This review covers [Cadence](https://github.com/muellerberndt/cadence) and the [robot demos](https://github.com/muellerberndt/cadence-demos). The development branch listed 1.0.0rc1 when reviewed. The trial and reproduction code use [0.110.1](https://github.com/muellerberndt/cadence/tree/v0.110.1). The recommendations below use interfaces present in that pinned version. No in-place upgrade was made.

## 1. Give the teacher the same view as the learner

The [nursery](https://github.com/muellerberndt/cadence/blob/v0.110.1/docs/teach.md#a-nursery-before-life) and [teaching on the learner’s own path](https://github.com/muellerberndt/cadence/blob/v0.110.1/docs/teach.md#teach-on-the-brains-own-path) describe alternating independent experience with demonstrations on states the learner reaches. The [robot arm example](https://github.com/muellerberndt/cadence-demos/blob/be01ee9bb02201d2bfc726439fd413389de6b84e/robot-arm/arm2/train.py#L202-L247) changes the teacher’s share during training.

In our [comparison](COMPARISON.md), greedy turns fell from 80/80 to 44/80 when the two forecasts tied. The dropped information cannot be recovered by repeating the same lesson. In the next simulation nursery, let Cadence reach unfamiliar corners, partial echoes and blocked headings. Teach a scan when evidence is ambiguous. Compare the returns after each turn. Keep simulator ground truth out of the observation. Give the teacher no authority over the physical commands.

Use [disagreement-only lessons](https://github.com/muellerberndt/cadence/blob/v0.110.1/docs/teach.md#lessons-only-where-the-answer-differs) for corrective practice. In a disposable probe, `learning_surprise=True` skipped 160 already-agreed rows and identified 36 disagreements when the cues were removed. An impossible label is still impossible. Only correct examples where the available observations support the answer. Reserve separate rooms for evaluation.

We ran a [first corrective pass](COMPARISON.md) on 264 observations reached in simulation. Fourteen prompted teaching. The candidate earned more reward on completed pairs but incurred more holds and failed to settle in one of twelve scenes. It remains offline.

## 2. Remember what Cadence requested and what the body actually did

The current policy has recent sensory history, working memory and recall. The four forecast offsets persist within a session. It does not use a dedicated [efference copy](https://github.com/muellerberndt/cadence/blob/v0.110.1/docs/memory.md#efference-copy), a fading trace of the action sampled by the brain. A construction probe with `efference_amplitude=0.1` increased this layout from 268 to 272 neurons and from 7,840 to 7,936 synapses. That verifies availability only.

Compare this option against an explicit previous-result input. Include whether the board held the request, both encoder deltas and measured yaw. A request that was vetoed must never be represented as executed movement. Test recovery from two similar front echoes reached by opposite turns. Save heading history and forecast offsets alongside the brain when resuming an episode. A neural checkpoint alone omits that wrapper state.

## 3. Tune the learner that receives the reward

[Actor rates](https://github.com/muellerberndt/cadence/blob/v0.110.1/docs/reward.md#actor-rates) and supervised lesson rates are separate. We lowered the supervised rates after the nursery. The real session retained actor rates 0.1 and 0.01. An offline copy can instead use `brain.retune(actor_eta=0.001, actor_eta_bias=0.0001)` before its first sampled action. In six short simulations this retained 160/160 greedy labels after each episode. The default actor retained 145–160. Rewards and hold counts were unchanged. No actor setting has shown superior exploration here.

Also test lower sampling temperatures on held-out scenarios. At 0.32 the policy sampled 23 stops on 40 synthetic stop cases, despite 40/40 greedy agreement. Measure safe refusals, path coverage and stall rate together. Keep deterministic physical limits independent of sampled actions.

For repeated time-limited sessions, examine [the reset contract](https://github.com/muellerberndt/cadence/blob/v0.110.1/docs/reward.md#decision-and-reset-contract). This trial treated the last observation as terminal. If a future time cutoff only interrupts a continuing task, evaluate bootstrapping from `brain.value(last)` instead of assigning zero continuation. End each session with no pending command.

## 4. Put speed work where it matters

The [CPU benchmark](BENCHMARK.md) found a median 4.24 ms for a proposal and feedback, and 7.03 ms for a compressed checkpoint. Uncompressed checkpoints took 1.47 ms at about 2.8 times the disk space. Their saved arrays and sampled continuation agreed. This is a useful local tradeoff for longer studies. It cannot explain the observed motion cadence. Median time from the triggering poll to a reply was 424 ms, including dispatch, Bluetooth, motor time and coast. The controller also deliberately waited between decisions. Those times are not raw radio latency.

Batch independent offline evaluations. A 160-row batch was about 7.7 times as fast as separate calls on this host. Keep dependent observations in time order. Fast settling is already enabled. A larger graph, different backend or a new release needs the same [closed-loop evaluation](https://github.com/muellerberndt/cadence/blob/v0.110.1/docs/evaluate.md#close-the-action-and-consequence-loop) before adoption.

## What would count as progress?

Compare the trained actor with an actor whose weights are frozen, a simple distance rule and a teacher operating with the same sensor history. Use multiple seeds and unseen layouts. Report the fraction of new bearings observed, forward distance, vetoes, stalls, minimum clearance and retained earlier skills. Log timing separately. Use independent simulator pose for scoring only. The original session supports a narrow claim about closed-loop control and plasticity. It cannot establish improved navigation from weight changes alone.
