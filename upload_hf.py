import argparse

from huggingface_hub import HfApi


def main():
    parser = argparse.ArgumentParser(description='Upload a LoRA adapter folder to the HuggingFace Hub.')
    parser.add_argument('folder', help='adapter folder, e.g. runs/e10_qwen35_4b_ew/adapter')
    parser.add_argument('repo', help='repo name without the user, e.g. ua-gec-e10_qwen35_4b_ew')
    parser.add_argument('--private', action='store_true')
    args = parser.parse_args()

    api = HfApi()
    repo_id = f"{api.whoami()['name']}/{args.repo}"
    api.create_repo(repo_id, private=args.private, exist_ok=True)
    api.upload_folder(folder_path=args.folder, repo_id=repo_id, ignore_patterns=['training_args.bin'])
    print('uploaded', repo_id)


if __name__ == '__main__':
    main()
