# FedShield | Review I rehearsal

## A five-minute talk

**First minute — why this project?**

“Imagine two hospitals want to train one image classifier. Each wants to keep its images on site. They can train copies of the same model locally and share the numbers the model learned. That is federated learning. Those numbers can still reveal information. My project asks how much accuracy, time and communication it costs to add privacy protections.”

The hospitals are an analogy. Your experiment uses ordinary object pictures from CIFAR-10. No patient data or hospital deployment is involved.

**Second minute — draw this from memory**

    Shared starting model
       |             |
    Client 0      Client 1
    22,500        22,500 images
       |             |
       learned model weights
               |
       Flower FedAvg
               |
       One updated model
               |
       Evaluate on unseen images

A model is a collection of adjustable numbers called weights. Training changes them to reduce prediction errors. If one weight ends up at 2 on one client and 4 on the other, equal data sizes give (2 + 4) / 2 = 3. If the second client had three times the examples, the answer would be 3.5. This happens across the model. Point out that the simulation uses one Python process and different image indices for each client.

**Third minute — run the demo after slide 12**

Start Docker Desktop before the review. Open PowerShell in the repository and run

    .\scripts\review-demo.ps1

While waiting, explain that 128 images per client keeps the demonstration short. Point to client IDs 0 and 1, examples, loss and duration. Then show the global test result. A loss is a training error score, not a percentage. The model makes one of ten predictions per picture. A test accuracy of 0.0996 means 9.96%. The small run is a check that the steps execute.

The last line confirms a separate encryption exercise. The script encrypts [1.25, -2.5], adds the encrypted vector to itself, decrypts and checks for approximately [2.5, -5]. CUDA False means it ran on CPU. The Git field may be unavailable inside Docker. The temporary demo results disappear when Docker exits.

**Fourth minute — show your saved work**

Open docs/g2-review.md and experiments/raw/round-1-metrics.json. Use these directly if Docker fails. Say these are previously recorded results. Avoid mixing in the other round files from a different experiment.

| Saved one-round run | Result |
|---|---:|
| Training images | 45,000 |
| Validation images | 5,000 |
| Validation accuracy | 14.22% |
| Test images | 10,000 |
| Test accuracy | 13.22% |

“That's 1,322 correct predictions out of 10,000. Uniform guessing averages 10%. This is weak performance. We established a working training and evaluation path. We still need a stronger multi-round baseline before judging the cost of privacy.”

**Fifth minute — distinguish the follow-up experiment**

“The live demo uses plain FedAvg. In a separate experiment we repeated ten rounds with three seeds, comparing plain training and two fixed noise levels. We recorded validation accuracy, loss, runtime and per-client privacy accounting. The CKKS check still runs separately.”

Use the [G3 table](g3-review.md) for exact values. The full G2 reference had more images and fewer rounds. Use the plain result from the same experiment when explaining a privacy cost.

## Present a longer run

Start `.\scripts\review-demo.ps1 -Rounds 10` as the audience settles. Choose up to 50 rounds for a longer session. Every round evaluates 15,000 images. On the project workstation the 50-round dashboard rehearsal took 4 min 24 s. Rehearse on the presentation CPU to set the pace.

- **Before round one**, ask "If two teams learn from different pictures, what should the next classifier inherit from each?" Trace one image to a client and one model update back to Flower using the [functionality map](../README.md#functionality-map).
- **When round one prints**, read the validation accuracy aloud. Ask the audience to predict whether the next value will rise. Every round uses the same 5,000 held-out validation images. A dip is worth discussing too.
- **At the final round**, compare the first and last validation values and point to each client's loss and time. For a chart, run the dashboard's 10- or 50-round preset ahead of the talk and open it from history. Its 512 images per client differ from the terminal demo's 128.
- **Close with the research question.** "We've seen two clients train one classifier. What will it cost in accuracy and time to protect their updates?" Show the separate encrypted addition check as the first arithmetic building block.

## Prepare the slides

- Slide 12 in the updated deck shows the saved G2 results. Explain why the live run uses fewer images. Only claim tests you can demonstrate. The current single-client test does not simulate a client crashing mid-round.
- Slides 13–14 — distinguish the later fixed-noise pilot from the original Review I scope. Adaptive noise and encrypted aggregation are planned. Show the CKKS check separately.
- Slide 15 — label the MNIST chart as published results. Your own dataset is CIFAR-10.
- Slide 16 — describe the FedShield column as proposed capabilities. Limit novelty claims to what you found in the papers you reviewed.
- Keep source code in reserve. If asked, show the experiment in `src/fedshield/entrypoints/simulation.py`, the round in `src/fedshield/core/coordinator.py` and the Flower adapter in `src/fedshield/extensions/aggregation/fedavg.py`. Keep private files closed.

## Practice questions

**What is a baseline?** A starting measurement so we can see what changes when protection is added.

**Why MobileNetV2?** It is a compact image classifier. The project pilot recorded about 2.24 million parameters. It suits our CPU experiments.

**What does IID mean here?** We shuffled the training set and divided it randomly, so the clients should have broadly similar class mixes. Real clients could have very different mixes.

**Why seed 42?** It fixes the original split and baseline initialization. G3 varies partition and initialization seeds while holding validation images fixed. DP sampling and noise use fresh randomness.

**Epoch versus round?** One local epoch is one pass over a client's examples. One federated round includes sharing the starting model, local training and combining the results.

**Validation versus test?** Use validation to choose settings. Reserve the test set for reporting. The current script prints both each round, so avoid choosing the best round by test accuracy.

**Why two protections?** DP-SGD clips gradients and adds noise to limit one record’s influence. We report conditional record-level estimates for each client. CKKS lets a server add encrypted numbers approximately. Model updates are still plaintext in these trials. The planned design keeps the decryption key separate from the aggregator.

**What did you personally do?** Describe your own actual contribution and any help you used. Be ready to draw the workflow, explain the numbers and identify what remains untested.

## Final rehearsal

Run the demo once, take a screenshot of the successful output, then practice with the terminal closed. Explain the project in one minute without reading. If you get stuck, return to three questions. What stays local? What gets averaged? What have we measured?
