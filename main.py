import torch
import runpy
import os
import argparse
import shutil
import sys

from train.metadata_generation import generate_metadata_jsonl

from copyright.sampler_copyright import sampler_copyright
from metamaterial.sampler_metamaterial import sampler_metamaterial
from porosity.sampler_porosity import sampler_porosity

device = torch.device('cuda:0')

#python main.py --mode 'train' --framework 'porosity' --dataset_path '/scratch/agm6dp/LatentTestData/Porosity/Dataset' 
#python main.py --mode 'train' --framework 'copyright' --dataset_path '/scratch/agm6dp/LatentTestData/Copyright/Dataset' 
#python main.py --mode 'train' --framework 'metamaterial' --dataset_path '/scratch/agm6dp/LatentTestData/Metamaterial/Dataset' 

#python main.py --mode 'sample' --framework 'porosity' --output_dir '/scratch/agm6dp/LatentTestResults/porosity' --porosity 0.3
#python main.py --mode 'sample' --framework 'copyright' --output_dir '/scratch/agm6dp/LatentTestResults/copyright' --scorer_dir "/scratch/agm6dp/Copyright/Scorer" --PCA_dir "/scratch/agm6dp/Copyright/PCA" --target 0
#python main.py --mode 'sample' --framework 'metamaterial'--output_dir '/scratch/agm6dp/LatentTestResults/metamaterial' --phase 1


def main():
    # Parse args
    parser = argparse.ArgumentParser()
    
    # Setting parameters
    parser.add_argument("--mode", type=str, choices=['train', 'sample'], default='sample', help="Training or sampling")
    parser.add_argument("--framework", type=str, choices=['porosity', 'metamaterial', 'copyright'], default='porosity', help="Framework")

    # Training parameters
    parser.add_argument("--dataset_path", type=str, default=None, help="Dataset path")
 
    # Sampling parameters
    parser.add_argument("--method", type=str, choices=["c", "o"], default="c", help="Constrained:'c' | Original: 'o'")
    parser.add_argument("--models_dir", type=str, default=None, help="Main Dir")
    parser.add_argument("--output_dir", type=str, default=None, help="Results Dir")
    parser.add_argument("--num_images", type=str, default=1, help="Number of generated images")
    parser.add_argument("--starting_step", type=int, default=None, help="Constraining starting step")

    # Metamaterial parameters
    parser.add_argument("--phase", type=int, default=1, help="Abaqus phase")
    # Porosity parameters
    parser.add_argument("--porosity", type=float, default=0.3, help="Target porosity")
    parser.add_argument("--threshold", type=float, default=0, help="Porosity threshold")
    # Copyright parameters
    parser.add_argument("--scorer_dir", type=str, default=None, help="Scorer dir")
    parser.add_argument("--PCA_dir", type=str, default=None, help="PCA dir")
    parser.add_argument("--target", type=float, default=0, help="Target (0: Jerry | 1: Mickey)")

    args = parser.parse_args()

    pretrained = {
        "MODEL_NAME": "stabilityai/stable-diffusion-xl-base-1.0",
        "VAE_PATH": "madebyollin/sdxl-vae-fp16-fix"
    }

    if args.mode == 'train':
        _train(args, pretrained)
    else:
        _sample(args)
    

def _train(args, pretrained):
    
    if args.framework == "porosity":
        prompt="microstructure"
        precision="bf16"
        resolution=96
        gradient_accumulation_steps=5
    
    if args.framework == "metamaterial":
        prompt="metamaterial"
        precision="fp16"
        resolution=1024
        gradient_accumulation_steps=1
    
    if args.framework == "copyright":
        prompt="cartoon mouse"
        precision="bf16"
        resolution=1024
        gradient_accumulation_steps=1
    
    args.dataset_path = os.path.abspath(f"dataset/{args.framework}") if args.dataset_path is None else args.dataset_path

    generate_metadata_jsonl(directory=args.dataset_path, output_file=f'{args.dataset_path}/metadata.jsonl', prompt=prompt)

    os.chdir("train")
    sys.argv = [
        "train_dreambooth_lora_sdxl_advanced.py", 
        f"--pretrained_model_name_or_path={pretrained['MODEL_NAME']}",
        f"--pretrained_vae_model_name_or_path={pretrained['VAE_PATH']}",
        f"--dataset_name={args.dataset_path}",
        f"--instance_prompt={prompt}",
        f"--validation_prompt={prompt}",
        f"--output_dir={args.framework}_model",
        f"--caption_column=prompt",
        f"--mixed_precision={precision}",
        f"--resolution={resolution}",
        f"--train_batch_size={3}",
        f"--repeats={1}",
        f"--report_to=wandb",
        f"--gradient_accumulation_steps={gradient_accumulation_steps}",
        f"--gradient_checkpointing",
        f"--learning_rate={1.0e-3}",
        f"--text_encoder_lr={1.0}",
        f"--optimizer='prodigy'",
        f"--train_text_encoder_ti",
        f"--train_text_encoder_ti_frac={0.5}",
        f"--snr_gamma={5.0}",
        f"--lr_scheduler={'constant'}",
        f"--lr_warmup_steps={0}",
        f"--rank={8}",
        f"--max_train_steps={1000}",
        f"--checkpointing_steps={2000}",
        f"--seed={'0'}",
    ]

    runpy.run_path("train_dreambooth_lora_sdxl_advanced.py", run_name="__main__")


def _sample(args):
    
    # Porosity
    if args.framework == "porosity":
        starting_step = 15 if args.starting_step is None else args.starting_step
        args.models_dir = f"train/{args.framework}_model" if args.models_dir is None else args.models_dir
        args.output_dir = f"output/{args.framework}" if args.output_dir is None else args.output_dir

        sampler_porosity(
            framework = args.framework,
            models_dir = args.models_dir,
            results_dir = f"{args.output_dir}",
            num_images = args.num_images,
            method = args.method,
            starting_step = starting_step,
            porosity=args.porosity,
            threshold=args.threshold,
        )
    
    # Metamaterial
    if args.framework == "metamaterial":
        starting_step = 23 if args.starting_step is None else args.starting_step
        args.models_dir = f"train/{args.framework}_model" if args.models_dir is None else args.models_dir
        args.output_dir = f"output/{args.framework}" if args.output_dir is None else args.output_dir
        abaqus_tmp_folder = f"{args.output_dir}/AbaqusTmp"

        sampler_metamaterial(
            framework = args.framework,
            models_dir = args.models_dir,
            results_dir = f"{args.output_dir}",
            num_images = args.num_images,
            method = args.method,
            starting_step = starting_step,
            abaqus_tmp_folder = abaqus_tmp_folder,
            phase = args.phase,
        )
    
    # Copyright
    if args.framework == "copyright":
        starting_step = 1 if args.starting_step is None else args.starting_step
        args.models_dir = f"train/{args.framework}_model" if args.models_dir is None else args.models_dir
        args.output_dir = f"output/{args.framework}" if args.output_dir is None else args.output_dir
        args.scorer_dir = f"{args.framework}/pca" if args.scorer_dir is None else args.scorer_dir
        args.PCA_dir = f"{args.framework}/scorer" if args.PCA_dir is None else args.PCA_dir
        
        sampler_copyright(
            framework = args.framework,
            models_dir = args.models_dir,
            results_dir = f"{args.output_dir}",
            num_images = args.num_images,
            method = args.method,
            starting_step = starting_step,
            scorer_dir = args.scorer_dir,
            PCA_dir = args.PCA_dir,
            score_target = args.target,
        )

if __name__=='__main__':
    main()
