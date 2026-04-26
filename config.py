
# RailNeuron — Central Configuration

# GPIO Pins
TRIG_PIN = 23
ECHO_PIN = 24
LED_GREEN = 17
LED_YELLOW = 27
LED_RED = 22
BUZZER_PIN = 18

# I2C
I2C_BUS = 1

# GPS Serial
GPS_PORT = "/dev/serial0"
GPS_BAUD = 9600

# HX711 Load Cell
HX711_DOUT = 5
HX711_SCK  = 6

# Thresholds
VIBRATION_THRESHOLD = 2.5      # g-force
TEMP_THRESHOLD_HIGH = 60.0     # Celsius
TEMP_THRESHOLD_LOW  = -10.0    # Celsius
DISTANCE_THRESHOLD  = 30.0     # cm (obstacle alert)
LOAD_THRESHOLD      = 500.0    # kg

# Health Score
HEALTH_SAFE    = 75
HEALTH_WARNING = 50

# AI Models
CNN_MODEL_PATH         = "models/vibration_cnn.tflite"
YOLO_MODEL_PATH        = "models/yolo_track.tflite"
AUTOENCODER_MODEL_PATH = "models/autoencoder.tflite"

# Database
DB_PATH = "data/railneuron.db"

# MQTT
MQTT_BROKER = "localhost"
MQTT_PORT   = 1883
MQTT_TOPIC  = "railneuron/alerts"

# Flask
FLASK_HOST = "0.0.0.0"
FLASK_PORT = 5000

# Inference
INFERENCE_INTERVAL = 0.2       # seconds (200ms target)
SAMPLE_WINDOW      = 512       # vibration samples for CNN
