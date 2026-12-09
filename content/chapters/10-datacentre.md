---
id: datacentre
title: The datacentre
number: 10
part: machine
asOf: 2026-12
summary: From one GPU to tens of thousands. Servers, racks and networks, the power and cooling they need, and what keeps a cluster running for months without losing its work.
---

One GPU cannot train a large model. Llama 3 405B was trained on up to 16,000 H100 GPUs [@llama3-2024]. Joining that many chips into one machine is an engineering problem in its own right: they must exchange data constantly, draw power reliably, shed their heat, and survive the failures that become routine at that scale.

This chapter climbs the levels of a training cluster, from the server to the building, using the cluster Meta described for Llama 3 as the running example.

## The server

GPUs come in servers of eight. In Llama 3's cluster each server held eight H100s and two CPUs, and the eight GPUs were joined by [[nvlink|NVLink]] [@llama3-2024]. NVIDIA's own eight-GPU server, the DGX H100, is documented in detail: 640 GB of GPU memory in total, NVLink switches giving 900 GB/s between GPUs, eight network cards of up to 400 Gb/s each, and a maximum power draw of 10.2 kW [@nvidia-dgx-h100].

::: box calc Where a server's power goes
Each H100 in Llama 3's cluster ran at a 700 W [[tdp|TDP]] [@llama3-2024]. Eight of them account for $8 \times 700 = 5{,}600$ W [@derived].

A DGX H100's maximum is 10.2 kW [@nvidia-dgx-h100], so the GPUs are about 55% of the server's maximum [@derived]. The rest goes to CPUs, memory, network cards, NVLink switches, fans, and the losses in converting mains power to the voltages chips need. The GPU's rating understates the power a GPU costs to run.
:::

Inside a server, NVLink is the fast path. Between servers, data must cross a network.

## The network

The connections between servers form the [[scale-out-network|scale-out network]]. Llama 3 used two kinds: RDMA over Converged Ethernet for the 405B model, and NVIDIA's InfiniBand for smaller models, both with 400 Gb/s links between GPUs [@llama3-2024]. "RDMA" means one machine can read and write another's memory directly, without involving its CPU, which is what makes the network fast enough for training.

::: box calc How much slower is the network?
400 Gb/s per GPU [@llama3-2024] is $400 / 8 = 50$ GB/s [@derived]. NVLink within a DGX H100 gives 900 GB/s [@nvidia-dgx-h100], about 18 times more [@derived].

That gap shapes how a model is split across a cluster. The parts that must talk most often are kept within a server, on NVLink. Only the parts that can tolerate slower, less frequent exchange cross the network. The distributed training chapter is largely about arranging this.
:::

### The shape of the network

Connecting thousands of GPUs so that any two can talk at full speed would need an enormous number of switches. Real networks are built in layers. Meta described the one for Llama 3 [@llama3-2024]:

1. **Rack.** Each [[rack]] holds 16 GPUs in two servers, connected by one top-of-rack switch [@llama3-2024].
2. **Pod.** 192 racks are joined by cluster switches into a pod of 3,072 GPUs with full bandwidth between any of them [@llama3-2024].
3. **Cluster.** Eight pods in one building are joined by aggregation switches into a cluster of 24,000 GPUs [@llama3-2024]. At this top layer the network is oversubscribed at 1 to 7 [@llama3-2024]: there is only one seventh of the bandwidth needed for every GPU to talk across pods at full speed at once [@derived].

::: box calc Counting the cluster
A pod has $192 \times 16 = 3{,}072$ GPUs [@derived]. Eight pods have $8 \times 3{,}072 = 24{,}576$ [@derived], the "24K" of the paper [@llama3-2024].

Within a pod, traffic flows at full speed. Between pods, it shares one seventh of the bandwidth [@llama3-2024]. The training software and the job scheduler are designed around this, placing the heaviest communication inside pods [@llama3-2024].
:::

::: box confusion A cluster is not one big computer
**The wrong idea:** a cluster of 16,000 GPUs is like one GPU that is 16,000 times larger [@llama3-2024].

**What is actually going on:** it is 16,000 separate chips [@llama3-2024] with separate memories, joined by links of very different speeds: NVLink inside a server, a fast network inside a pod, and a slower shared network between pods. Moving data between them costs time, and every step of training must wait for the slowest exchange. Getting good performance means splitting the work so that most communication happens over the fastest links and overlaps with computation. Llama 3 reached 38% to 43% of peak arithmetic across its cluster [@llama3-2024], and a large part of the gap is communication and waiting.
:::

## Power

Every watt a GPU uses must be delivered and then removed as heat. A training cluster is an industrial electricity load.

{{explorer power}}

{{explorer power preset="llama"}}

::: box calc The power of a training cluster
16,384 H100s make 2,048 eight-GPU servers [@derived]. At the DGX maximum of 10.2 kW each [@nvidia-dgx-h100] that is 20.9 MW of servers at full draw [@derived]. If they average 80% of maximum [@assume], about 16.7 MW [@derived].

The building needs more than the servers. [[pue|PUE]], power usage effectiveness, is the facility's total power divided by the power reaching its computing equipment. Google reports a fleet-wide average of 1.09 for 2025 [@google-pue]. At that PUE the facility draws about $16.7 \times 1.09 \approx 18.2$ MW [@derived].

Running all year is $18.2 \text{ MW} \times 8{,}760$ hours, about 160,000 MWh [@derived]. At the US average industrial price of 9.52 cents per kWh in September 2026 [@eia-epm-5-6a], that is roughly 15 million dollars of electricity a year [@derived].
:::

Training also stresses the power grid in a way most loads do not. All the GPUs in a training run work in lockstep, so they speed up and slow down together. When they all pause at once, for example to wait for a checkpoint or for a network exchange, the whole data centre's power can swing by tens of megawatts almost instantly [@llama3-2024]. The Llama 3 team calls this an ongoing challenge as training grows [@llama3-2024].

### Cooling and PUE

Nearly all the electricity a computer uses ends up as heat, and the heat has to go somewhere. Cooling is most of the overhead that PUE measures. Google's page explains that a PUE closer to 1.0 means nearly all the energy goes to computing [@google-pue].

The difference matters at this scale. Google cites the Uptime Institute's 2025 survey for an industry average PUE of 1.54 [@google-pue]. The same 16.7 MW of servers would then need about 25.7 MW, an extra 7.5 MW of overhead [@derived].

{{explorer power preset="inefficient"}}

Dense GPU racks push cooling hard. Air cooling moves heat with fans and chilled air; as power per rack rises, more data centres pipe liquid to cold plates on the chips themselves, because liquid carries heat away far more effectively than air. How much power a rack can hold, and so how many GPUs fit in a building, is often set by cooling and power delivery rather than by floor space.

Even the weather shows up. Llama 3's training throughput varied by 1% to 2% over the day, because higher midday temperatures affected how fast the GPUs could run [@llama3-2024].

::: box confusion PUE does not measure how efficient the computing is
**The wrong idea:** a data centre with a low PUE uses its energy efficiently for AI.

**What is actually going on:** PUE only measures overhead: how much extra power the building uses beyond what reaches the servers. It says nothing about how much useful work the servers do with their share. A cluster with an excellent PUE running GPUs at low utilisation, or running an inefficient model, can waste far more energy than the building's overhead. Energy per useful result depends on the chips, the software and the utilisation as well as the building. The energy chapter returns to this.
:::

## Keeping it running

At this scale, failures are not exceptional; they are the weather. During a 54-day period of Llama 3 405B's training, there were 466 job interruptions, 419 of them unexpected, and about 78% of those were attributed to confirmed or suspected hardware problems [@llama3-2024].

::: box calc How often does something break?
466 interruptions in 54 days [@llama3-2024] is one every $54 \times 24 / 466 \approx 2.8$ hours [@derived]. Counting only the 419 unexpected ones, about one every 3.1 hours [@derived].

A training run lasting months will be interrupted hundreds of times. Without a way to resume quickly, it would never finish.
:::

The defence is the [[checkpoint]]: periodically saving the full state of the run, weights and optimiser state included, so it can resume from the last save. Llama 3's storage system offered 240 PB on 7,500 servers, with sustained throughput of 2 TB/s and peaks of 7 TB/s [@llama3-2024]. Checkpoints are bursty: every GPU writes its share at once, between 1 MB and 4 GB per GPU, saturating the storage for short periods [@llama3-2024].

::: box calc The size of a checkpoint
At 16 bytes per parameter for weights and optimiser state [@rajbhandari2020-zero], 405 billion parameters need about $405 \times 10^9 \times 16 \approx 6.5$ TB [@derived].

At a sustained 2 TB/s [@llama3-2024], writing that takes about 3 seconds if every GPU writes in parallel and nothing else uses the storage [@derived]. Spread across 16,384 GPUs it is about 0.4 GB each [@derived], within the paper's range of 1 MB to 4 GB per GPU [@llama3-2024].
:::

There is a trade-off. Checkpoint too rarely and each failure loses hours of work. Checkpoint too often and the run spends its time saving instead of training. The Llama 3 team aimed to cut the time GPUs pause for checkpoints so they could checkpoint more often [@llama3-2024].

A subtler problem is the straggler: one GPU that still works but runs slowly, holding up thousands of others that must wait for it at every synchronisation. Llama 3's team built tools to find the slow links among the communications of its process groups [@llama3-2024].

::: deeper engineer
**Why lockstep makes everything harder.** Data-parallel and pipeline training synchronise all GPUs many times per step. The step time is set by the slowest participant, so one slow GPU, cable or switch port degrades the whole run. At scale, the tail of the latency distribution matters more than its average.

**Oversubscription is a bet.** A 1:7 oversubscribed top layer [@llama3-2024] is much cheaper than full bandwidth everywhere. It works only if the software keeps the heaviest traffic, the frequent exchanges within tensor and pipeline groups, inside pods, and sends only the less frequent data-parallel exchanges across them. Meta describes its parallelism layout and scheduler as aware of this network topology [@llama3-2024].

**Power delivery at scale.** Large swings in a load of tens of megawatts are a problem for the grid and for on-site equipment. Approaches include smoothing GPU power in software, keeping GPUs busy with dummy work during pauses, and on-site energy storage. Which are used, and how, is mostly not public {as of 2026-12}.

**Storage tiers.** Checkpoints go to a distributed file system, while the training data streams from the same or another system. A checkpoint can be written first to fast local or nearby storage and then copied out in the background, so GPUs resume sooner.
:::

::: deeper code
A minimal checkpointing pattern in PyTorch. Real systems shard the state across GPUs and write in parallel:

```python cite=assume
import torch

def save(step, model, opt, path):
    torch.save({"step": step,
                "model": model.state_dict(),
                "optim": opt.state_dict()}, f"{path}/ckpt_{step}.pt")

def resume(model, opt, file):
    state = torch.load(file, map_location="cpu")
    model.load_state_dict(state["model"])
    opt.load_state_dict(state["optim"])
    return state["step"]

for step in range(start, total_steps):
    train_step()
    if step % 500 == 0:
        save(step, model, opt, "/checkpoints")
```

The interval of 500 steps is arbitrary [@assume]. The right interval balances the time a checkpoint takes against the work lost, on average, at each failure.
:::

::: box history From server rooms to campuses
Data centres began as rooms of general-purpose servers, cooled by air and drawing modest power per rack. Training large models changed the shape: thousands of GPUs that must act as one machine, specialised networks with no oversubscription inside a pod, and power densities that push towards liquid cooling. Meta's description of Llama 3's cluster, a single building holding 24,000 GPUs [@llama3-2024], shows the scale reached by 2024. Larger campuses have been announced since {as of 2026-12}; the energy chapter looks at what is known about their scale.
:::

::: box why Why this matters
The datacentre turns the abstract compute budgets of the scaling-laws chapter into concrete demands: megawatts of power, specific network designs, months of reliable operation. Those demands are why AI now features in electricity planning, chip export rules and local planning disputes, the subjects of Part III.
:::

::: box connects Where this goes next
- The [distributed training](#/chapters/distributed-training) chapter splits a model across this hierarchy of links.
- The [energy](#/chapters/energy) chapter puts AI's electricity use in national and global context.
- The [economics](#/chapters/economics) chapter adds the cost of the chips and the buildings.
:::

## What ages fastest

Cluster sizes, rack power and cooling designs change quickly, and most operators publish little detail {as of 2026-12}. Meta's Llama 3 description is used here because it is unusually complete. Electricity prices and PUE figures are dated where quoted.
