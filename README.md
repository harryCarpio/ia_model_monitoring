# ia_model_monitoring

## Setup Instructions

### Prerequisites
- Python 3.8 or higher installed on your system

### Creating and Installing the Virtual Environment

1. **Create a virtual environment (.venv)**
   ```bash
   python3.13 -m venv .venv
   ```

2. **Activate the virtual environment**
   - On Windows (PowerShell):
     ```bash
     .\.venv\Scripts\Activate.ps1
     ```
   - On Windows (Command Prompt):
     ```bash
     .venv\Scripts\activate.bat
     ```
   - On macOS/Linux:
     ```bash
     source .venv/bin/activate
     ```

3. **Install the requirements**
   ```bash
   pip install -r requirements.txt
   ```

### Running the Application

Once the dependencies are installed, you can run the application scripts from the `src/` directory:

```bash
python src/app.py
python src/entrenar_modelo_base.py
python src/monitoreo_modelo.py
python src/simulador_sensores.py
```