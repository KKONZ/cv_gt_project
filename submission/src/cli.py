"""Development CLI: train / predict / evaluate / evaluate-sequence subcommands."""

import argparse
from pathlib import Path

import evaluate as evaluate_module
import evaluate_sequence as evaluate_sequence_module
import predict as predict_module
import train as train_module
from predict import DEFAULT_CONF_THRESHOLD, DEFAULT_NMS_IOU

DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "classification"


def main():
    """Parse CLI args and dispatch to the selected subcommand."""
    parser = argparse.ArgumentParser(description="cv_gt_project pipeline handler")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Train a classifier on the crop-level dataset")
    train_parser.add_argument("--model", choices=["scratch", "vgg16"], required=True)
    train_parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR,
                               help="Directory with train/ and test/ crop subfolders (see data_prep/make_classification_dataset.py)")
    train_parser.add_argument("--epochs", type=int, default=10)
    train_parser.add_argument("--batch-size", type=int, default=32)
    train_parser.add_argument("--lr", type=float, default=1e-2)
    train_parser.add_argument("--num-workers", type=int, default=4)
    train_parser.add_argument("--max-train-samples", type=int, default=None,
                               help="Subsample the train split, e.g. for a quick smoke test")
    train_parser.add_argument("--max-val-samples", type=int, default=None,
                               help="Subsample the val split, e.g. for a quick smoke test")
    train_parser.add_argument("--validations-per-epoch", type=int, default=5,
                               help="How many validation checks to run per epoch")
    train_parser.add_argument("--patience", type=int, default=10,
                               help="Stop early after this many validation checks with no improvement")
    train_parser.add_argument("--val-fraction", type=float, default=0.15,
                               help="Fraction of the train split held out as a genuine validation set "
                                    "(the test split is never used during training - see evaluate.py)")

    predict_parser = subparsers.add_parser("predict", help="Run region proposal + classification on a single image")
    predict_parser.add_argument("--model", choices=["scratch", "vgg16"], required=True)
    predict_parser.add_argument("--image", required=True, help="Path to the image to run prediction on")
    predict_parser.add_argument("--checkpoint", default=None, help="Defaults to checkpoints/<model>.pt")
    predict_parser.add_argument("--proposal-method", choices=["mser", "sliding_window"], default="mser")
    predict_parser.add_argument("--conf-threshold", type=float, default=DEFAULT_CONF_THRESHOLD)
    predict_parser.add_argument("--nms-iou", type=float, default=DEFAULT_NMS_IOU)
    predict_parser.add_argument("--save-vis", default=None, help="Optional path to save an annotated output image")
    predict_parser.add_argument("--correct-orientation", action="store_true",
                                 help="Run the standalone orientation check (checkpoints/orientation.pt) "
                                      "before region proposal, to detect/undo gross 0/90/180/270 rotation")
    predict_parser.add_argument("--orientation-checkpoint", default=None,
                                 help="Defaults to checkpoints/orientation.pt")

    eval_parser = subparsers.add_parser("evaluate", help="Report accuracy, per-class precision/recall/F1, "
                                                          "and a confusion matrix on the held-out test split")
    eval_parser.add_argument("--model", choices=["scratch", "vgg16"], required=True)
    eval_parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    eval_parser.add_argument("--checkpoint", default=None, help="Defaults to checkpoints/<model>.pt")
    eval_parser.add_argument("--batch-size", type=int, default=64)
    eval_parser.add_argument("--num-workers", type=int, default=4)

    eval_seq_parser = subparsers.add_parser("evaluate-sequence",
                                             help="Run the full proposal+classify+assemble pipeline on labeled "
                                                  "test images and report exact-sequence-match accuracy")
    eval_seq_parser.add_argument("--model", choices=["scratch", "vgg16"], required=True)
    eval_seq_parser.add_argument("--sample-dir", default=Path(__file__).resolve().parent.parent / "data" / "sample_test",
                                  help="Directory with images/ + digitStruct.json (see data_prep/make_sample_data.py)")
    eval_seq_parser.add_argument("--checkpoint", default=None, help="Defaults to checkpoints/<model>.pt")
    eval_seq_parser.add_argument("--proposal-method", choices=["mser", "sliding_window"], default="mser")
    eval_seq_parser.add_argument("--conf-threshold", type=float, default=DEFAULT_CONF_THRESHOLD)
    eval_seq_parser.add_argument("--nms-iou", type=float, default=DEFAULT_NMS_IOU)
    eval_seq_parser.add_argument("--max-images", type=int, default=None,
                                  help="Evaluate only the first N images - slow at full test-set scale "
                                       "since full region proposal runs per image")

    args = parser.parse_args()

    if args.command == "train":
        train_module.train(args.data_dir, args.model, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
                            num_workers=args.num_workers, max_train_samples=args.max_train_samples,
                            max_val_samples=args.max_val_samples, validations_per_epoch=args.validations_per_epoch,
                            patience=args.patience, val_fraction=args.val_fraction)
    elif args.command == "predict":
        predict_module.predict(args.image, args.model, checkpoint_path=args.checkpoint,
                                proposal_method=args.proposal_method, conf_threshold=args.conf_threshold,
                                nms_iou=args.nms_iou, save_vis=args.save_vis,
                                correct_rotation=args.correct_orientation,
                                orientation_checkpoint=args.orientation_checkpoint)
    elif args.command == "evaluate":
        evaluate_module.evaluate(args.data_dir, args.model, checkpoint_path=args.checkpoint,
                                  batch_size=args.batch_size, num_workers=args.num_workers)
    elif args.command == "evaluate-sequence":
        evaluate_sequence_module.evaluate_sequences(args.sample_dir, args.model, checkpoint_path=args.checkpoint,
                                                      proposal_method=args.proposal_method,
                                                      conf_threshold=args.conf_threshold, nms_iou=args.nms_iou,
                                                      max_images=args.max_images)


if __name__ == "__main__":
    main()
