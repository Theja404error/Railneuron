# RailNeuron Configuration Template
# Copy this file to config.py and fill in your credentials

# GPIO Pin Configuration
TRIG_PIN     = 23
ECHO_PIN     = 24
LED_GREEN    = 17
LED_YELLOW   = 27
LED_RED      = 22
BUZZER_PIN   = 18
HX711_DOUT   = 5
HX711_SCK    = 6

# GPS Serial
GPS_PORT     = "/dev/serial0"
GPS_BAUD     = 9600

# Model Paths
CNN_MODEL_PATH         = "/home/bimbo/railneuron/models/vibration_cnn.tflite"
AUTOENCODER_MODEL_PATH = "/home/bimbo/railneuron/models/autoencoder.tflite"

# Database
DATABASE_PATH = "/home/bimbo/railneuron/data/railneuron.db"

# Flask Server
FLASK_HOST   = "0.0.0.0"
FLASK_PORT   = 5000

# Thresholds
VIBRATION_THRESHOLD  = 2.5
TEMP_THRESHOLD_HIGH  = 60
TEMP_THRESHOLD_LOW   = -10
DISTANCE_THRESHOLD   = 30
LOAD_THRESHOLD       = 500
HEALTH_SAFE          = 75
HEALTH_WARNING       = 50

# Inference
SAMPLE_WINDOW       = 512
INFERENCE_INTERVAL  = 0.2
