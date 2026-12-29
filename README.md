# 4680 cell models

Models, parameter sets and measurement data for 4680 cylindrical lithium-ion cells (and an ageing dataset of 50 Ah prismatic cells), from the
AI-VOLT group, AAU Energy, Aalborg University. Each paper has its own folder with its data, code and
instructions.

| Paper | Status | Folder |
|---|---|---|
| Parameterisation of NMC and LFP 4680 cells for electrochemical and thermal modelling | in revision, parameter sets version 1.3; preprint of the submitted version [arXiv:2611.01938](https://arxiv.org/abs/2611.01938) | [`Parameterisation-of-NMC-and-LFP-4680-cells/`](Parameterisation-of-NMC-and-LFP-4680-cells/) |
| Parameter sets and bench data for NMC and LFP 4680 cylindrical lithium-ion cells (dataset for a FAIR² Data Article) | in preparation | [`Dataset-Parameter-sets-and-bench-data-for-NMC-and-LFP-4680-cells/`](Dataset-Parameter-sets-and-bench-data-for-NMC-and-LFP-4680-cells/) |
| Multi-Timescale Thermal Doyle–Fuller–Newman Model of LiFePO₄ 4680 Cells for Dynamic Loads from Milliseconds to Hours | preprint [arXiv:2612.28995](https://arxiv.org/abs/2612.28995); manuscript for J. Electrochem. Soc. | branch [`Multi-timescale-thermal-DFN-of-LFP-4680-cells`](https://github.com/RemusTeodorescu/4680-cell-models/tree/Multi-timescale-thermal-DFN-of-LFP-4680-cells/Multi-timescale-thermal-DFN-of-LFP-4680-cells) |
| Advanced BMS with Soft Short-Circuit Detection Using a Sensorless Multi-Timescale Thermal DFN Model and a GRU Detector | preprint [arXiv:2612.29564](https://arxiv.org/abs/2612.29564); manuscript for Future Batteries | [`Micro-short-circuit-detection-in-LFP-4680-modules/`](Micro-short-circuit-detection-in-LFP-4680-modules/) (resistor-test data, 3-D cell model, battery pack twin, GRU detector) |
| Ageing of 50 Ah prismatic NMC cells (CALB L148N50B) under fast charging with constant current and current pulses: cleaned dataset of 29 cells | dataset, open | [`calb50-ageing-dataset/`](calb50-ageing-dataset/) |

## Licence

Code: MIT. Data and parameter sets: CC BY 4.0, with the exceptions stated in each folder (see `LICENSE`); the dataset folder is ODC-BY 1.0 (its `LICENSE.md`).

## Citation

Please cite the paper of the folder you use and this repository (`CITATION.cff`).

Contact: Remus Teodorescu, AAU Energy, Aalborg University (ret@energy.aau.dk).
