# Which machine, and how much RAM, for each model

Find your model in the first table and read across: the card memory, the RAM of the computer and the disk. The
installer prints the same answer for your machine before it downloads anything (`kindi cards` and `kindi models`
print it too). "Measured" means that we or a user ran it; a blank is a value that we have not measured.

## Models that run on the card

| Model | Download | Card memory (one card) | Two cards | Host RAM | Notes |
|---|---|---|---|---|---|
| Ternary-Bonsai-2 2B | 0.43 GB | 0.9 GB | | 4 GB | the only model for a 1 GB card (Quadro K420) |
| Ternary-Bonsai-2 4B | 0.95 GB | 1.9 GB | | | |
| Ternary-Bonsai-2 9B | 2.0 GB | 3.8 GB | | | |
| Ternary-Bonsai-2 27B | 5.9 GB | 7.6 GB | 3.8 GB on each | 14 GB free at the first start (about 5 GB with two K1200) | 19 GB of disk |
| Ternary-Bonsai-2.5 27B | 6.0 GB | 7.8 GB | 4.0 GB on each | | |
| Nemotron 3.5 Bolt E4B (Gemma 4) | 4.2 GB | 3.3 GB | 2.4 GB on each | | Maxwell (sm_50) or later |
| Nemotron 3.5 Lightning 30B-A3B | 9.5 GB | 5.8 GB | | | on a card of 6 to 8 GB the least used experts stay in host RAM; a card of 10 GB holds all of it |
| AH-Nanbeige4.3-33B IQ3_XXS | 13.1 GB | 16.2 GB | the layers go over 1 to N cards: 15.5 GB in total and 0.7 GB more for each card | | sm_80 or later, or Tesla P100 |

A larger card gives the same model a longer context. The card memory is what the model needs at the installer's
default context (`kindi models` shows it for your machine). The first start reads the model file and builds the pack,
so it needs free RAM; a later start needs less.

## Models that need a large host

| Model | Card | Host RAM | Disk | What the host does |
|---|---|---|---|---|
| Qwen3.8-Flash-Next (125B, IQ3_S, 83.6 GB) | NVIDIA sm_50 or later, 8 GB free (12 GB or more is better) | see the three cases below | about 92 GB | the card holds the dense layers and the most used experts; the CPU computes the other experts from RAM |
| DeepSeek-V4.1-Flash (552B, UD-Q4_K_XL, about 494 GB) | NVIDIA sm_50 or later, 12 GB or more | 496 GiB or more (`MemTotal`) for the ram profile; less RAM and an NVMe drive for the nvme profile | about 530 GB | the whole model stays in the page cache (ram), or the experts stream from the drive (nvme) |

### Flash-Next on 64, 96 and 128 GB hosts

Flash-Next reads most of its 50 GB of experts for every token. They have to stay in RAM. The 29 GB of embedding tables
can also be locked in RAM. They need RAM on top of the experts: the engine takes the lock only when the RAM that is
available covers the experts, the tables plus a quarter, and 16 GB for the system (about 102 GB available). The
engine decides this when it starts, and the installer prints the case that applies to your machine:

| RAM available | Case | What Kindi does |
|---|---|---|
| about 102 GB or more | all in RAM | the experts stay in RAM and the tables are locked in RAM |
| about 66 GB to 102 GB (a 96 GB host) | experts in RAM | the experts stay in RAM; the tables are not locked and are read for each token (about 17 random rows). A fast drive helps. `KINDI_QXG_PLE_LOCK=1` forces the lock |
| less than about 66 GB | disk | part of the experts is read from the drive for each token, much slower. Use an NVMe drive |

In 0.8.0 and earlier, the lock did not count the experts unless `KINDI_QXG_PIN=1` was set. On a 92 GB host the lock took 29 GB
next to the 50 GB of experts, and the machine thrashed for 77 minutes. `python -m kindi.memfit flashnext --ram-gb N`
prints the case for N GB of RAM.

## Hosts with no card, and hosts with a small card

| Host | Models |
|---|---|
| x86-64 CPU with AVX2 and no card | the 2B, 4B and 9B (the CPU engine, `KINDI_DEVICE=cpu`); Flash-Next on the CPU needs the host RAM of the table above |
| AMD graphics in the processor (Radeon 780M, 840M, 8060S) | the 2B, 4B, 9B and 27B; the memory is host memory ([AMD.md](AMD.md)) |
| a card of 1 to 2 GB | the 2B (1 GB), the 4B (2 GB) |
| a card of 4 GB | the 9B; two cards of 4 GB run the 27B together |
| a card of 8 GB | the 27B, the Nemotron models, and Lightning 30B-A3B with part of its experts in host RAM |

For each card family and its settings, see [CARDS.md](CARDS.md).
