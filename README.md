LSTM demo

This folder contains a demo for running an LSTM-based hand gesture recognizer locally. It assumes you have a trained PyTorch model saved as `model/lstm_attn.pth`.


2. Install dependencies:

   pip install -r requirements.txt

Running the demo

- `demo.py` is the main script that captures webcam frames, runs MediaPipe hand landmark extraction, preprocesses landmarks (min-max bbox normalization), assembles a sequence buffer, and runs a PyTorch LSTM model for gesture prediction.

- Expected layout:

  LSTM/
  ├─ demo.py
  ├─ requirements.txt
  ├─ README.md
  └─ model/
     ├─ lstm_attn.pth

To run:

   python demo.py

Notes

- The demo uses MediaPipe for landmark extraction. If you have a GPU-enabled PyTorch installation, ensure your environment can access CUDA. Otherwise it will run on CPU.