# Data

**IDRiD.** The study uses the segmentation subset of the Indian Diabetic Retinopathy Image Dataset (Porwal et al., *Data* 2018, 3(3):25, https://doi.org/10.3390/data3030025). The copy used here was Zenodo record 17219542, whose page states CC BY 4.0. Download it from the source and cite the dataset. This repository holds no IDRiD image or mask.

**Refined IDRiD.** The annotation check uses the masks of Chankhachon et al. (*Data* 2026, 11(2):30), Zenodo record 18676805 (https://doi.org/10.5281/zenodo.18676805), whose page states CC BY 4.0. The first version of that record, 17615903, holds only the training part. No refined image or mask is included here.

**DDR.** The external test uses the lesion segmentation part of DDR (Li et al., *Information Sciences* 2019, 501:511-522, https://doi.org/10.1016/j.ins.2019.06.011), from https://github.com/nkicsl/DDR-dataset. Its licence is CC BY-NC-SA 4.0, which excludes commercial use. No image or mask is included here, and detectors trained on it are not distributed.

**TJDR.** The second external set is TJDR (Mao et al. 2023, https://arxiv.org/abs/2312.15389), from https://github.com/NekoPii/TJDR. The repository carries an Apache 2.0 licence file. It does not say whether the licence covers the photographs, which are offered separately through Google Drive and OneDrive, so no photograph, mask or crop is included here. The paper states that consent was obtained and that identifying information was removed.

**Real Fundus.** The strength of real degradation was measured in the 120 photograph pairs of Deng et al. (2022, https://arxiv.org/abs/2201.00466), from https://github.com/dengzhuo-AI/Real-Fundus. The page states no licence. The paper reports an ethics exemption from Shenzhen Eye Hospital. Only summary statistics are included here.

For IDRiD, any folder layout works if the original file names are kept (`IDRiD_01.jpg`, `IDRiD_01_HE.tif`, `IDRiD_01_MA.tif`).

**Tables in `results/`.** These hold totals per photograph or per group. Photographs are labelled C01, C02 and so on, in order. There are no coordinates, lesion identifiers or images. The labels are not a secret code, because the test photographs are public, but they are not needed for the analysis.

**Kept private by the authors.** Per-lesion records (`private_views.csv` and similar), because they hold image names and lesion locations in bulk and are not needed to check the statistics; checkpoints, until their licence and storage are settled; and records from DeepDRiD and EyePACS, which have their own terms and are not part of this study.
