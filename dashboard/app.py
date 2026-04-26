from flask import Flask, render_template, jsonify, send_file, Response, request
from flask_socketio import SocketIO, emit
import threading
import time
import sys
import csv
import io
import os
import qrcode
sys.path.append('/home/bimbo/railneuron')
from config import *
from edge.data_logger import get_recent_readings, get_recent_alerts, init_db
from edge.settings_manager import get_settings

app = Flask(__name__)
app.config['SECRET_KEY'] = 'railneuron2025'
socketio = SocketIO(
    app,
    cors_allowed_origins="*",
    ping_timeout=60,
    ping_interval=25,
    async_mode='threading'
)

latest_data = {
    "timestamp":"--","magnitude":0.0,"temperature":0.0,
    "distance":0.0,"weight":0.0,"latitude":13.0827,
    "longitude":80.2707,"speed":0.0,"health_score":100,
    "status":"SAFE","vibration_class":"NORMAL",
    "thermal_anomaly":False,"rul_days":365,
    "obstacle_count":0,"learner":{},"alerts":[]
}

report_generator = None
defect_counts    = {}
learner          = None
settings_mgr     = get_settings()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/latest')
def api_latest():
    return jsonify(latest_data)

@app.route('/api/history')
def api_history():
    rows = get_recent_readings(50)
    return jsonify([{
        "id":r[0],"timestamp":r[1],"magnitude":r[4],
        "temperature":r[5],"distance":r[7],"weight":r[8],
        "health_score":r[13],"status":r[14]
    } for r in rows])

@app.route('/api/alerts')
def api_alerts():
    rows = get_recent_alerts(20)
    return jsonify([{
        "id":r[0],"timestamp":r[1],"alert_type":r[2],
        "severity":r[3],"message":r[4]
    } for r in rows])

@app.route('/api/learner')
def api_learner():
    import dashboard.app as self_module
    if self_module.learner:
        return jsonify(self_module.learner.get_status())
    return jsonify({})

@app.route('/api/export')
def api_export():
    rows = get_recent_readings(200)
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow([
        'ID','Timestamp','AccelX','AccelY','AccelZ',
        'Magnitude','Temperature','Ambient','Distance',
        'Weight','Latitude','Longitude','Speed',
        'HealthScore','Status'
    ])
    for r in rows:
        writer.writerow(r)
    output.seek(0)
    return app.response_class(
        output.getvalue(),
        mimetype='text/csv',
        headers={"Content-Disposition":
                 "attachment;filename=railneuron_data.csv"}
    )

@app.route('/api/camera')
def api_camera():
    p = "/home/bimbo/railneuron/data/current_frame_ann.jpg"
    if not os.path.exists(p):
        p = "/home/bimbo/railneuron/data/current_frame.jpg"
    if os.path.exists(p):
        return send_file(p, mimetype='image/jpeg')
    return jsonify({"error":"No frame"}), 404

@app.route('/api/generate_report', methods=['POST'])
def api_generate_report():
    import dashboard.app as self_module
    try:
        if self_module.report_generator:
            recent = get_recent_alerts(20)
            self_module.report_generator.generate_and_send(
                self_module.latest_data,
                self_module.defect_counts, recent
            )
            return jsonify({
                "success":True,
                "message":"Report generation started."
            })
        return jsonify({
            "success":False,
            "message":"Report generator not available"
        }), 500
    except Exception as e:
        return jsonify({"success":False,"message":str(e)}), 500

@app.route('/api/settings', methods=['GET', 'POST'])
def api_settings():
    if request.method == 'POST':
        try:
            data = request.get_json()
            settings_mgr.update(data)
            return jsonify({"success":True,"settings":settings_mgr.get()})
        except Exception as e:
            return jsonify({"success":False,"message":str(e)}), 500
    return jsonify(settings_mgr.get())

@app.route('/api/test_alert', methods=['POST'])
def api_test_alert():
    import dashboard.app as self_module
    try:
        data = request.get_json()
        alert_type = data.get('type', 'all')

        test_data = {
            "status":"DANGER","health_score":20,
            "magnitude":3.5,"temperature":72.0,
            "obstacle_count":5,"vibration_class":"MAJOR_CRACK",
            "thermal_anomaly":True,"rul_days":3,
            "latitude":13.0827,"longitude":80.2707,
            "timestamp":time.strftime('%Y-%m-%dT%H:%M:%S')
        }

        messages = []
        if alert_type in ['email','all']:
            try:
                import dashboard.app as m
                if hasattr(m, 'email_mgr') and m.email_mgr:
                    m.email_mgr._send(
                        "🧪 RailNeuron Test Alert",
                        "This is a test alert from the dashboard.\n"
                        "All systems working!"
                    )
                    messages.append("Email sent ✓")
            except Exception as e:
                messages.append(f"Email failed: {e}")

        if alert_type in ['sms','all']:
            try:
                if hasattr(self_module, 'sms_mgr') and self_module.sms_mgr:
                    self_module.sms_mgr._send(
                        "RailNeuron test SMS from dashboard."
                    )
                    messages.append("SMS sent ✓")
            except Exception as e:
                messages.append(f"SMS failed: {e}")

        if alert_type in ['voice','all']:
            try:
                if hasattr(self_module, 'voice_mgr') and self_module.voice_mgr:
                    self_module.voice_mgr.queue.put(
                        "This is a test alert. "
                        "Rail Neuron system is working."
                    )
                    messages.append("Voice queued ✓")
            except Exception as e:
                messages.append(f"Voice failed: {e}")

        return jsonify({
            "success":True,
            "messages":messages if messages else ["Test triggered"]
        })
    except Exception as e:
        return jsonify({"success":False,"message":str(e)}), 500

@app.route('/api/qrcode')
def api_qrcode():
    try:
        import socket
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()

        url = f"http://{ip}:{FLASK_PORT}"
        qr  = qrcode.QRCode(box_size=10, border=2)
        qr.add_data(url)
        qr.make()
        img = qr.make_image()

        buf = io.BytesIO()
        img.save(buf)
        buf.seek(0)
        return Response(buf.getvalue(), mimetype='image/png')
    except Exception as e:
        print(f"[QR] Error: {e}")
        return jsonify({"error":str(e)}), 500

@socketio.on('connect')
def on_connect():
    import dashboard.app as self_module
    emit('update', self_module.latest_data)
    print("[Dashboard] Client connected")

@socketio.on('disconnect')
def on_disconnect():
    print("[Dashboard] Client disconnected")

def push_updates():
    import dashboard.app as self_module
    while True:
        try:
            socketio.emit('update', self_module.latest_data)
        except Exception as e:
            print(f"[Dashboard] Push error: {e}")
        time.sleep(0.5)

if __name__ == '__main__':
    init_db()
    t = threading.Thread(target=push_updates, daemon=True)
    t.start()
    socketio.run(app, host=FLASK_HOST, port=FLASK_PORT, debug=False)
