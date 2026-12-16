
import sys
import time

sys.path.insert(0, 'src')

from macroradiomics.batch import process_single_case
from macroradiomics.extractors import (
    BowelExtractor,
    HepatobiliaryExtractor,
    OrganMorphologyExtractor,
    CardiothoracicExtractor,
    KidneyExtractor,
    AppendixExtractor,
    FluidGasExtractor,
    VascularExtractor,
    BoneExtractor,
)

CASE_ID = 'AC421363e'
IMAGE_PATH = '/scratch/railabs/ld258/dataset/merlin/merlinabdominalctdataset/merlin_data/AC421363e.nii.gz'
MASK_PATHS = {
    'organ_seg': '/scratch/railabs/ld258/dataset/merlin/segmentation/total/AC421363e.nii.gz',
    'body': '/scratch/railabs/ld258/dataset/merlin/segmentation/body/AC421363e.nii.gz',
    'cysts': '/scratch/railabs/ld258/dataset/merlin/segmentation/kidney_cysts/AC421363e.nii.gz',
}

extractors = [
    ('Bone (fast)', BoneExtractor(fast_mode=True)),
    ('Bowel (fast)', BowelExtractor(fast_mode=True)),
    ('OrganMorphology', OrganMorphologyExtractor()),
    ('Hepatobiliary (fast)', HepatobiliaryExtractor(fast_mode=True)),
    ('Cardiothoracic', CardiothoracicExtractor()),
    ('Kidney', KidneyExtractor()),
    ('Appendix', AppendixExtractor()),
    ('FluidGas', FluidGasExtractor()),
    ('Vascular (fast)', VascularExtractor(fast_mode=True)),
    ('Bone', BoneExtractor()),
]

print('Timing each extractor (fast and regular mode):')
print('=' * 60)

total = 0
for name, extractor in extractors:
    start = time.time()
    result = process_single_case(
        case_id=CASE_ID,
        image_path=IMAGE_PATH,
        mask_paths=MASK_PATHS,
        extractors=[extractor],
        segmentation_type='totalsegmentator'
    )
    elapsed = time.time() - start
    total += elapsed
    status = 'OK' if result['status'] == 'success' else 'FAIL'
    print(f'{name:25s}: {elapsed:6.2f}s [{status}]')

print('=' * 60)
print(f'TOTAL: {total:.2f}s')
