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
python src/simulador_sensores.py
python src/entrenar_modelo_base.py
python src/monitoreo_modelo.py
python src/app.py
```

## Docker Setup

This project includes Docker configuration for containerized execution using Python 3.13 on Ubuntu.

### Prerequisites for Docker
- Docker installed on your system
- Docker Compose installed

### Building and Running with Docker Compose

1. **Build the Docker image and run the container**
   ```bash
   docker-compose up --build
   ```

2. **Run in detached mode** (background)
   ```bash
   docker-compose up -d --build
   ```

3. **View logs**
   ```bash
   docker-compose logs -f
   ```

4. **Stop the container**
   ```bash
   docker-compose down
   ```

### Manual Docker Build and Run

If you prefer to build and run manually:

```bash
# Build the image
docker build -t ia-model-monitoring:latest .

# Run the container
docker run -it -p 8000:8000 ia-model-monitoring:latest
```

### Container Details

- **Base OS**: Ubuntu (latest)
- **Python Version**: 3.13
- **Execution**: The container automatically runs:
  1. `simulador_sensores.py` - Sensor simulator
  2. `entrenar_modelo_base.py` - Model training
  3. `app.py` - Application server
- **Exposed Port**: 8000 (for the app server)
- **Data Storage**: Models and reports are created inside the container at `/app/models` and `/app/reports` respectively