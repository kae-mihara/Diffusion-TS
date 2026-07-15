import re
import torch
from engine.logger import Logger
from engine.solver import Trainer
from Data.build_dataloader import build_dataloader
from Utils.io_utils import load_yaml_config, seed_everything, instantiate_from_config
import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--name', default='fog_s01')
parser.add_argument('--config_file', default='Config/fog.yaml')
parser.add_argument('--output', default='OUTPUT')
parser.add_argument('--tensorboard', action='store_true', default=False)
parser.add_argument('--milestone', type=int, default=10)
parser.add_argument('--test_subject', '--test-subject', dest='test_subject', required=True)
parser.add_argument('--seed', type=int, default=12345)
parser.add_argument('--cudnn_deterministic', action='store_true')
parser.add_argument('opts', default=None, nargs=argparse.REMAINDER)
args = parser.parse_args()
args.save_dir = f'{args.output}/{args.name}'

match = re.search(r'(?:^|[_-])s(\d{1,2})(?:$|[_-])', args.name, flags=re.IGNORECASE)
test_subject = f"{int(args.test_subject):02d}"
if match and f"{int(match.group(1)):02d}" != test_subject:
    raise ValueError(
        f"Fold mismatch: --name implies {int(match.group(1)):02d}, "
        f"but --test-subject is {test_subject}."
    )

seed_everything(args.seed, cudnn_deterministic=args.cudnn_deterministic)
config = load_yaml_config(args.config_file)
config['dataloader']['train_dataset']['params']['test_subject'] = test_subject

model      = instantiate_from_config(config['model']).cuda()
classifier = instantiate_from_config(config['classifier']).cuda()
dataloader = build_dataloader(config, args)
logger     = Logger(args)
trainer    = Trainer(config, args, model, dataloader, logger)

trainer.load(args.milestone)
trainer.train_classfier(classifier)
trainer.save_classifier(trainer.milestone_classifier)
