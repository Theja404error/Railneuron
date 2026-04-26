import os
import sys
import smtplib
import threading
from datetime import datetime
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.mime.base import MIMEBase
from email import encoders

sys.path.append('/home/bimbo/railneuron')

EMAIL_SENDER   = "your_email@gmail.com"
EMAIL_PASSWORD = "your_app_password"
EMAIL_RECEIVER = "recipient@gmail.com"

REPORT_DIR = "/home/bimbo/railneuron/data/reports"

class ReportGenerator:
    def __init__(self):
        os.makedirs(REPORT_DIR, exist_ok=True)
        print("[Report] Generator initialised ✓")

    def generate_pdf(self, data, defects, alerts):
        try:
            from reportlab.lib.pagesizes import A4
            from reportlab.lib import colors
            from reportlab.lib.styles import getSampleStyleSheet
            from reportlab.platypus import (
                SimpleDocTemplate, Paragraph, Spacer,
                Table, TableStyle, HRFlowable
            )
            from reportlab.lib.units import mm

            ts       = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f"{REPORT_DIR}/RailNeuron_Report_{ts}.pdf"

            doc    = SimpleDocTemplate(
                filename, pagesize=A4,
                leftMargin=20*mm, rightMargin=20*mm,
                topMargin=20*mm,  bottomMargin=20*mm
            )
            styles = getSampleStyleSheet()
            story  = []

            # Title
            from reportlab.platypus import Paragraph
            from reportlab.lib.styles import ParagraphStyle
            from reportlab.lib.enums import TA_CENTER, TA_LEFT

            title_style = ParagraphStyle(
                'title',
                fontSize=20, textColor=colors.HexColor('#1D9E75'),
                alignment=TA_CENTER, fontName='Helvetica-Bold',
                spaceAfter=4
            )
            sub_style = ParagraphStyle(
                'sub',
                fontSize=10, textColor=colors.grey,
                alignment=TA_CENTER, spaceAfter=2
            )
            h2_style = ParagraphStyle(
                'h2',
                fontSize=13, textColor=colors.HexColor('#1D9E75'),
                fontName='Helvetica-Bold', spaceAfter=6,
                spaceBefore=12
            )
            normal = ParagraphStyle(
                'normal2', fontSize=10,
                textColor=colors.black, spaceAfter=4
            )

            story.append(Paragraph("RailNeuron", title_style))
            story.append(Paragraph(
                "IoT-Enabled Neural Edge Computing Framework", sub_style
            ))
            story.append(Paragraph(
                "Real-Time Railway Defect Classification Report", sub_style
            ))
            story.append(Spacer(1, 4*mm))
            story.append(HRFlowable(
                width="100%", thickness=2,
                color=colors.HexColor('#1D9E75')
            ))
            story.append(Spacer(1, 4*mm))

            # Report info
            story.append(Paragraph("Report Information", h2_style))
            info_data = [
                ['Generated', datetime.now().strftime('%Y-%m-%d %H:%M:%S')],
                ['System',    'RailNeuron v1.0'],
                ['Location',  f"{data.get('latitude',0):.4f}, "
                              f"{data.get('longitude',0):.4f}"],
                ['Status',    data.get('status', 'SAFE')],
                ['Health Score', f"{data.get('health_score', 100)}%"],
            ]
            info_table = Table(info_data, colWidths=[60*mm, 110*mm])
            info_table.setStyle(TableStyle([
                ('FONTNAME',    (0,0),(-1,-1), 'Helvetica'),
                ('FONTSIZE',    (0,0),(-1,-1), 10),
                ('TEXTCOLOR',   (0,0),(0,-1),  colors.grey),
                ('TEXTCOLOR',   (1,0),(1,-1),  colors.black),
                ('ROWBACKGROUNDS',(0,0),(-1,-1),
                 [colors.HexColor('#f6f8fa'), colors.white]),
                ('GRID',        (0,0),(-1,-1), 0.5, colors.HexColor('#e0e0e0')),
                ('PADDING',     (0,0),(-1,-1), 6),
            ]))
            story.append(info_table)

            # Sensor readings
            story.append(Paragraph("Sensor Readings", h2_style))
            sensor_data = [
                ['Sensor', 'Value', 'Status'],
                ['Vibration (ADXL345)',
                 f"{data.get('magnitude',0):.3f} g",
                 'NORMAL' if data.get('magnitude',0)<2.5 else 'HIGH'],
                ['Rail Temperature (MLX90614)',
                 f"{data.get('temperature',0):.1f} °C",
                 'NORMAL' if 0<data.get('temperature',0)<60 else 'ANOMALY'],
                ['Obstacle Distance (HC-SR04)',
                 f"{data.get('distance',999)} cm",
                 'CLEAR' if data.get('distance',999)>30 else 'OBSTACLE'],
                ['Load / Weight (HX711)',
                 f"{data.get('weight',0):.1f} kg",
                 'NORMAL'],
                ['GPS Location',
                 f"{data.get('latitude',0):.4f}, "
                 f"{data.get('longitude',0):.4f}",
                 'ACTIVE' if data.get('gps_fix') else 'NO FIX'],
                ['Camera Obstacles',
                 str(data.get('obstacle_count', 0)),
                 'CLEAR' if data.get('obstacle_count',0)==0 else 'DETECTED'],
            ]

            def status_color(s):
                if s in ['HIGH','ANOMALY','OBSTACLE','DETECTED']:
                    return colors.HexColor('#B71C1C')
                return colors.HexColor('#1B5E20')

            s_table = Table(
                sensor_data,
                colWidths=[70*mm, 60*mm, 40*mm]
            )
            s_style = [
                ('FONTNAME',  (0,0),(-1,0),  'Helvetica-Bold'),
                ('FONTNAME',  (0,1),(-1,-1), 'Helvetica'),
                ('FONTSIZE',  (0,0),(-1,-1), 10),
                ('BACKGROUND',(0,0),(-1,0),  colors.HexColor('#1D9E75')),
                ('TEXTCOLOR', (0,0),(-1,0),  colors.white),
                ('GRID',      (0,0),(-1,-1), 0.5, colors.HexColor('#e0e0e0')),
                ('PADDING',   (0,0),(-1,-1), 6),
                ('ROWBACKGROUNDS',(0,1),(-1,-1),
                 [colors.HexColor('#f6f8fa'), colors.white]),
            ]
            for i, row in enumerate(sensor_data[1:], 1):
                s_style.append((
                    'TEXTCOLOR', (2,i), (2,i),
                    status_color(row[2])
                ))
            s_table.setStyle(TableStyle(s_style))
            story.append(s_table)

            # AI results
            story.append(Paragraph("AI Inference Results", h2_style))
            ai_data = [
                ['Model', 'Result', 'Confidence'],
                ['1D-CNN (Vibration)',
                 data.get('vibration_class', 'NORMAL'),
                 'High'],
                ['Autoencoder (Anomaly)',
                 'ANOMALY' if data.get('thermal_anomaly') else 'NORMAL',
                 'High'],
                ['RUL Estimation',
                 f"{data.get('rul_days', 365)} days",
                 'Medium'],
            ]
            ai_table = Table(ai_data, colWidths=[70*mm, 60*mm, 40*mm])
            ai_table.setStyle(TableStyle([
                ('FONTNAME',  (0,0),(-1,0),  'Helvetica-Bold'),
                ('FONTNAME',  (0,1),(-1,-1), 'Helvetica'),
                ('FONTSIZE',  (0,0),(-1,-1), 10),
                ('BACKGROUND',(0,0),(-1,0),  colors.HexColor('#1D9E75')),
                ('TEXTCOLOR', (0,0),(-1,0),  colors.white),
                ('GRID',      (0,0),(-1,-1), 0.5, colors.HexColor('#e0e0e0')),
                ('PADDING',   (0,0),(-1,-1), 6),
                ('ROWBACKGROUNDS',(0,1),(-1,-1),
                 [colors.HexColor('#f6f8fa'), colors.white]),
            ]))
            story.append(ai_table)

            # Defect summary
            story.append(Paragraph("Defect Summary", h2_style))
            total = sum(defects.values())
            def_data = [
                ['Defect Type', 'Count', 'Severity'],
                ['Major Cracks',
                 str(defects.get('MAJOR_CRACK', 0)), 'CRITICAL'],
                ['Micro Cracks',
                 str(defects.get('MICRO_CRACK', 0)), 'HIGH'],
                ['Ball Faults',
                 str(defects.get('BALL_FAULT',  0)), 'HIGH'],
                ['Inner Race Faults',
                 str(defects.get('INNER_RACE',  0)), 'CRITICAL'],
                ['Outer Race Faults',
                 str(defects.get('OUTER_RACE',  0)), 'HIGH'],
                ['Thermal Anomalies',
                 str(defects.get('THERMAL',     0)), 'MEDIUM'],
                ['TOTAL', str(total), ''],
            ]
            def_table = Table(def_data, colWidths=[80*mm, 40*mm, 50*mm])
            def_table.setStyle(TableStyle([
                ('FONTNAME',    (0,0),(-1,0),   'Helvetica-Bold'),
                ('FONTNAME',    (0,-1),(-1,-1),  'Helvetica-Bold'),
                ('FONTNAME',    (0,1),(-1,-2),   'Helvetica'),
                ('FONTSIZE',    (0,0),(-1,-1),   10),
                ('BACKGROUND',  (0,0),(-1,0),
                 colors.HexColor('#1D9E75')),
                ('BACKGROUND',  (0,-1),(-1,-1),
                 colors.HexColor('#f0f0f0')),
                ('TEXTCOLOR',   (0,0),(-1,0),    colors.white),
                ('GRID',        (0,0),(-1,-1),
                 0.5, colors.HexColor('#e0e0e0')),
                ('PADDING',     (0,0),(-1,-1),   6),
            ]))
            story.append(def_table)

            # Recent alerts
            if alerts:
                story.append(Paragraph("Recent Alerts", h2_style))
                al_data = [['Time', 'Type', 'Severity', 'Message']]
                for a in alerts[:10]:
                    al_data.append([
                        a.get('timestamp','')[-8:] if isinstance(a,dict)
                        else str(a[1])[-8:],
                        a.get('alert_type','') if isinstance(a,dict)
                        else str(a[2]),
                        a.get('severity','') if isinstance(a,dict)
                        else str(a[3]),
                        a.get('message','') if isinstance(a,dict)
                        else str(a[4]),
                    ])
                al_table = Table(
                    al_data,
                    colWidths=[25*mm, 35*mm, 25*mm, 85*mm]
                )
                al_table.setStyle(TableStyle([
                    ('FONTNAME',  (0,0),(-1,0),  'Helvetica-Bold'),
                    ('FONTNAME',  (0,1),(-1,-1), 'Helvetica'),
                    ('FONTSIZE',  (0,0),(-1,-1), 9),
                    ('BACKGROUND',(0,0),(-1,0),
                     colors.HexColor('#1D9E75')),
                    ('TEXTCOLOR', (0,0),(-1,0),  colors.white),
                    ('GRID',      (0,0),(-1,-1),
                     0.5, colors.HexColor('#e0e0e0')),
                    ('PADDING',   (0,0),(-1,-1), 5),
                    ('ROWBACKGROUNDS',(0,1),(-1,-1),
                     [colors.HexColor('#f6f8fa'), colors.white]),
                    ('WORDWRAP',  (3,1),(3,-1),  'CJK'),
                ]))
                story.append(al_table)

            # Recommendation
            story.append(Spacer(1, 6*mm))
            story.append(HRFlowable(
                width="100%", thickness=1,
                color=colors.HexColor('#e0e0e0')
            ))
            story.append(Spacer(1, 4*mm))
            story.append(Paragraph("Recommendation", h2_style))

            rul = data.get('rul_days', 365)
            sc  = data.get('health_score', 100)
            if sc < 50 or rul < 7:
                rec = ("IMMEDIATE ACTION REQUIRED: Critical defects "
                       "detected. Schedule emergency maintenance "
                       "within 24 hours.")
            elif sc < 75 or rul < 30:
                rec = ("MAINTENANCE RECOMMENDED: Track shows signs of "
                       "degradation. Schedule maintenance within 7 days.")
            else:
                rec = ("SYSTEM HEALTHY: No immediate action required. "
                       "Continue regular monitoring schedule.")
            story.append(Paragraph(rec, normal))

            story.append(Spacer(1, 4*mm))
            story.append(Paragraph(
                "Generated by RailNeuron IoT System | "
                "Dept. of E&CE, SVCE Bengaluru 2025-26",
                ParagraphStyle('footer', fontSize=8,
                               textColor=colors.grey,
                               alignment=TA_CENTER)
            ))

            doc.build(story)
            print(f"[Report] PDF generated: {filename}")
            return filename

        except Exception as e:
            print(f"[Report] PDF error: {e}")
            return None

    def send_email(self, pdf_path, data):
        try:
            sc     = data.get('health_score', 100)
            status = data.get('status', 'SAFE')
            rul    = data.get('rul_days', 365)
            ts     = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

            msg            = MIMEMultipart()
            msg['Subject'] = f"RailNeuron Report — {status} | Score:{sc}%"
            msg['From']    = EMAIL_SENDER
            msg['To']      = EMAIL_RECEIVER

            body = f"""
RailNeuron Inspection Report

Generated : {ts}
Status    : {status}
Health    : {sc}%
RUL       : {rul} days
Location  : {data.get('latitude',0):.4f}, {data.get('longitude',0):.4f}

Dashboard : http://192.168.137.182:5000

Please find the detailed PDF report attached.

-- RailNeuron IoT System
   Dept. of E&CE, SVCE Bengaluru
            """
            msg.attach(MIMEText(body, 'plain'))

            if pdf_path and os.path.exists(pdf_path):
                with open(pdf_path, 'rb') as f:
                    part = MIMEBase('application', 'octet-stream')
                    part.set_payload(f.read())
                encoders.encode_base64(part)
                part.add_header(
                    'Content-Disposition',
                    f'attachment; filename="{os.path.basename(pdf_path)}"'
                )
                msg.attach(part)

            with smtplib.SMTP_SSL("smtp.gmail.com", 465) as s:
                s.login(EMAIL_SENDER, EMAIL_PASSWORD)
                s.sendmail(EMAIL_SENDER, EMAIL_RECEIVER, msg.as_string())

            print(f"[Report] Email sent with PDF ✓")
            return True

        except Exception as e:
            print(f"[Report] Email error: {e}")
            return False

    def generate_and_send(self, data, defects, alerts):
        def _run():
            print("[Report] Generating report...")
            pdf = self.generate_pdf(data, defects, alerts)
            if pdf:
                self.send_email(pdf, data)
        threading.Thread(target=_run, daemon=True).start()


if __name__ == "__main__":
    from edge.data_logger import get_recent_alerts
    rg = ReportGenerator()
    test_data = {
        "timestamp":       datetime.now().isoformat(),
        "status":          "WARNING",
        "health_score":    72,
        "magnitude":       1.8,
        "temperature":     42.5,
        "distance":        85.0,
        "weight":          45.0,
        "latitude":        13.0827,
        "longitude":       80.2707,
        "gps_fix":         True,
        "obstacle_count":  0,
        "vibration_class": "MICRO_CRACK",
        "thermal_anomaly": False,
        "rul_days":        45
    }
    test_defects = {
        "MAJOR_CRACK": 2, "MICRO_CRACK": 7,
        "BALL_FAULT":  1, "INNER_RACE":  0,
        "OUTER_RACE":  0, "THERMAL":     1
    }
    alerts = get_recent_alerts(10)
    rg.generate_and_send(test_data, test_defects, alerts)
    import time
    time.sleep(10)
    print("Done!")
