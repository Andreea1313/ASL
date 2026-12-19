Reproducing the experiment (Colab):
Open the notebook in Google Colab and select a GPU runtime for training.
Run the first cell to download the dataset. Note the printed folder path (.../asl_alphabet_train/asl_alphabet_train).
Run the cell that mounts Google Drive (outputs are saved there).
Run the cell that writes asl_recognition.py, then train, using the dataset folder from step 2:
bash
python asl_recognition.py --data_dir <DATASET_FOLDER> --out_dir /content/drive/MyDrive/asl_outputs \
    --epochs_head 5 --epochs_finetune 10
Switch to a CPU runtime (the benchmark disables the GPU), run the cell that writes benchmark.py, then the patch cell (adds INT8 dynamic range and 1,000 calibration images), then:
bash
python benchmark.py --data_dir <DATASET_FOLDER> --out_dir /content/drive/MyDrive/asl_outputs

Outputs in the output folder: training_curves.png, confusion_matrix.png, classification_report.txt, benchmark_results.csv, benchmark.png, the Keras models and the .tflite files. GPU training is not bit-for-bit repeatable, so expect small differences.

Main hyperparameters:
Parameter	Value
Input	224 x 224 x 3, raw 0-255 (rescaling inside the model)
Head	Dropout 0.3 + Dense(29, softmax)
Stage 1	5 epochs, Adam, learning rate 1e-3, backbone frozen
Stage 2	10 epochs, learning rate 1e-4, last 40 layers unfrozen, BatchNorm frozen
Batch size	64
Augmentation	rotation 0.08, zoom 0.15, translation 0.1, brightness 0.2, contrast 0.2 (no flips)
Callbacks	checkpoint, early stopping (patience 4), ReduceLROnPlateau (factor 0.3, patience 2)
Seed	42
Real-time webcam app

Runs locally on the CPU. Install the dependencies:

bash
pip install opencv-python numpy
pip install ai-edge-litert      # or tflite-runtime, or tensorflow
pip install mediapipe           # optional, for automatic hand cropping

Copy the exported model and labels into realtime/Model/. The script's default model name is asl_fp16.tflite; benchmark.py writes this file, and the training script writes labels.json. (The training script's own FP16 export is named asl_mobilenetv3_fp16.tflite, so rename it or pass --model.) Then run:

bash
python realtime/app/[realtime_script].py --mediapipe
Option	Default	Meaning
--model, --labels	Model/asl_fp16.tflite, Model/labels.json	model and class names
--camera	0	webcam index (try 1 if it fails to open)
--threads	2	CPU threads
--mediapipe	off	automatic hand crop instead of the fixed centre box
--hand_model	none	hand_landmarker.task, needed by newer MediaPipe versions
--conf	0.6	minimum confidence for a frame to count
--smooth	7	frames in the majority vote
--hold	1.2	seconds a sign must be held to be typed
--no_mirror	off	disable the mirrored preview

Keys: q quit, c clear text, m toggle mirror. Hold a sign for about a second to type it. space adds a blank, del removes the last letter, and a doubled letter needs a different sign or an empty hand between the two letters.

The script accepts float-input models (FP32, FP16, INT8 dynamic range). The fully quantized INT8 model is rejected.
