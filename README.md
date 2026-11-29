# Campus Brief

Campus Brief turns an English campus notice into a checklist with six fields: event title, event date, location, registration deadline, eligibility, and required actions. Users can paste text, upload a poster image, or upload a PDF with selectable text. The checklist shows source excerpts so users can check the extracted details.

## Run locally

Install 64-bit Python 3.11. On the repository page, select **Code → Download ZIP**, extract the ZIP, and open a terminal in the folder containing `app.py` and `requirements.txt`.

Follow the commands for your operating system. The first run requires internet access to install the Python packages and download the model. The app runs on a CPU.

### macOS

```bash
python3.11 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt
export NOTICE_MODEL_PATH="deepset/roberta-base-squad2"
./.venv/bin/python -m streamlit run app.py
```

If `python3.11` is unavailable on a lab Mac where Python 3.11 is installed at `~/.local/bin/python3.11`, use `"$HOME/.local/bin/python3.11" -m venv .venv` for the first command.

### Windows (PowerShell)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:NOTICE_MODEL_PATH = "deepset/roberta-base-squad2"
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## Try an example

Open the **Local URL** shown in the terminal. Select **Text**, click **Load example**, then click **Generate**. Compare the checklist on the right with the notice on the left.

Press **Ctrl+C** in the terminal to stop the app. To start it again in a new terminal, open the same project folder and run the last two commands for your operating system. Saved records are stored locally in `data/history.sqlite3`.

## Model

Campus Brief uses [deepset/roberta-base-squad2](https://huggingface.co/deepset/roberta-base-squad2) for extractive question answering. The model revision is `adc3b06f79f797d1c575d5479d6f5efe54a9e3b4`. The model is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
