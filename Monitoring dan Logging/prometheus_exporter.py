from flask import Flask, request, jsonify, Response
import requests
import time
import psutil
from prometheus_client import Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST

app = Flask(__name__)

# ===== METRICS =====
REQUEST_TOTAL = Counter("ml_requests_total", "Total request ke model")
REQUEST_SUCCESS = Counter("ml_prediction_success_total", "Jumlah prediksi berhasil")
REQUEST_FAILED = Counter("ml_prediction_failed_total", "Jumlah prediksi gagal")
REQUEST_LATENCY = Histogram("ml_request_latency_seconds", "Waktu inference model")

CPU_USAGE = Gauge("node_cpu_usage_percent", "CPU usage")
RAM_USAGE = Gauge("node_ram_usage_percent", "RAM usage")

# ===== PROMETHEUS METRICS =====
@app.route("/metrics")
def metrics():
    CPU_USAGE.set(psutil.cpu_percent())
    RAM_USAGE.set(psutil.virtual_memory().percent)
    return Response(generate_latest(), mimetype=CONTENT_TYPE_LATEST)

# ===== PREDICT ENDPOINT =====
@app.route("/predict", methods=["POST"])
def predict():
    start = time.time()
    REQUEST_TOTAL.inc()

    try:
        response = requests.post(
            "http://127.0.0.1:5001/invocations",
            json=request.get_json(),
            timeout=5
        )

        REQUEST_LATENCY.observe(time.time() - start)

        if response.status_code == 200:
            REQUEST_SUCCESS.inc()
            return jsonify(response.json())
        else:
            REQUEST_FAILED.inc()
            return jsonify({"error": "Model error"}), 500

    except Exception as e:
        REQUEST_FAILED.inc()
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000)