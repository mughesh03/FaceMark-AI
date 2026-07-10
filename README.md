# FaceMark AI — Smart Attendance System (MTCNN)

A beautiful, fully client-side face-recognition attendance web app.

Everything runs **in your browser** — the webcam feed, MTCNN face detection,
face descriptors, matching, and the attendance log. No servers, no uploads,
no privacy concerns.

**Live demo:** [https://facemark-theta.vercel.app/](https://facemark-theta.vercel.app/)

![tech](https://img.shields.io/badge/MTCNN-face--api.js-8b5cf6)
![lang](https://img.shields.io/badge/HTML%20%2F%20CSS%20%2F%20JS-vanilla-06b6d4)
![storage](https://img.shields.io/badge/storage-localStorage-10b981)
![live](https://img.shields.io/badge/live-Vercel-000000?logo=vercel&logoColor=white)

---

## ✨ Features

- **Two-click workflow** — a landing page with two big cards: *Train Your Image*
  and *Live Attendance*.
- **MTCNN detection** — uses the Multi-task Cascaded CNN through
  `face-api.js` to locate faces + landmarks.
- **Face recognition** — 128-D face descriptors + `FaceMatcher` for identity
  matching.
- **Guided training** — the camera opens, auto-captures **30 samples** while
  you rotate your head, then saves your signature.
- **Live attendance** — recognized name appears in a big banner at the top,
  attendance is stamped with the local date & time, optional voice greeting.
- **Records dashboard** — searchable, date-filterable list of attendance
  events. One-click **CSV export**.
- **User management** — delete registered users; delete individual or all
  attendance rows.
- **Modern UI** — glassmorphism, gradients, animated background blobs, live
  detection overlay with corner brackets, confetti on successful training.
- **Fully offline / private** — 100% client-side, data lives in
  `localStorage`.

---

## 🌐 Live demo

Open the deployed app in Chrome or Edge:

**[https://facemark-theta.vercel.app/](https://facemark-theta.vercel.app/)**

1. Wait for the navbar to show **Models ready** (green dot).
2. Click **Train Your Image**, enter your name, and capture 30 face samples.
3. Click **Live Attendance**, start the camera, and get recognized automatically.

> Camera access requires HTTPS. The Vercel deployment is served over HTTPS, so
> webcam access works out of the box.

---

## 📁 Project structure

```
facedectection-main/
├── index.html          → SPA shell (Home / Train / Attendance / Records)
├── style.css           → All styling (glassmorphic dark theme)
├── script.js           → App logic (MTCNN, training, attendance, records)
├── face-api.min.js     → face-api.js bundle (includes MTCNN)
├── models/             → Pre-trained model weights (MTCNN + landmarks + recognition)
└── lables/             → (legacy, no longer used — kept for reference)
```

---

## 🚀 Run locally

Browsers block camera access and model file loading when a page is opened
directly from disk (`file://`). Serve the folder over a local web server —
pick whichever option you already have installed.

### Option 1 — Python (recommended, comes pre-installed on Windows 11)

```powershell
cd C:\Users\mughe\Desktop\facedectection-main
python -m http.server 5500
```

Then open **http://localhost:5500** in Chrome / Edge.

### Option 2 — Node.js

```powershell
cd C:\Users\mughe\Desktop\facedectection-main
npx --yes http-server -p 5500 -c-1
```

### Option 3 — VS Code / Cursor "Live Server"

Install the *Live Server* extension, right-click `index.html` → **Open with
Live Server**.

> ⚠️ **HTTPS or localhost required for camera.** Modern browsers only expose
> `getUserMedia` on `https://` or `http://localhost`. Localhost is fine.

---

## 📖 How to use

1. **Wait for models to load** — top-right of the navbar shows a green dot
   when MTCNN, landmarks and recognition nets are ready.
2. **Train Your Image**
   1. Click *Train Your Image* on the home page.
   2. Enter your name.
   3. Click **Start Training** — grant camera permission.
   4. Slowly turn your head **left / right / up / down**. Progress bar
      fills as 30 face samples are collected.
   5. On completion, a confetti burst confirms your signature is saved.
3. **Live Attendance**
   1. Click *Live Attendance* on the home page.
   2. Click **Start Camera** and grant camera permission.
   3. Look at the camera — your name appears in the big top banner and a
      voice greeting says *"Hello, &lt;name&gt;"*.
   4. The row is added to *Today's Attendance* on the right, and to the
      permanent records log.
   5. Re-detection within 30 minutes doesn't create duplicates (configurable).
4. **Records**
   1. Click *Records* in the top nav.
   2. Search by name, filter by date range.
   3. Click **Export CSV** to download `attendance_YYYY-MM-DD.csv`.
   4. Manage registered users (delete removes the user & their history).

---

## ⚙️ Configuration knobs

Edit `CONFIG` at the top of `script.js`:

| Key                        | Meaning                                                        | Default |
| -------------------------- | -------------------------------------------------------------- | ------- |
| `TRAINING_SAMPLES`         | How many face samples to capture during training               | `30`    |
| `CAPTURE_INTERVAL_MS`      | Min gap between two successful training captures               | `350`   |
| `DETECTION_INTERVAL_MS`    | Attendance-loop tick (lower = smoother but heavier)            | `500`   |
| `RECOGNITION_THRESHOLD`    | FaceMatcher distance cutoff (lower = stricter)                 | `0.5`   |
| `ATTENDANCE_COOLDOWN_MIN`  | Ignore repeat detections of same user within N minutes         | `30`    |
| `MTCNN_OPTS.minFaceSize`   | Smallest face MTCNN will detect (pixels)                       | `120`   |

---

## 🧠 Tech stack

- **HTML5 / CSS3 / vanilla ES2020** — no build step, no framework.
- **[face-api.js](https://github.com/justadudewhohacks/face-api.js)** — MTCNN
  detector + FaceLandmark68 + FaceRecognitionNet (128-D descriptors).
- **Web APIs** — `getUserMedia` (camera), `Canvas 2D` (overlay), Web Speech
  API (voice greeting), `localStorage` (persistence).
- **[Vercel](https://vercel.com/)** — static hosting for the live demo.

---

## 🩹 Troubleshooting

| Symptom                                 | Fix                                                              |
| --------------------------------------- | ---------------------------------------------------------------- |
| "Models ready" never turns green        | You're opening via `file://`. Serve over `http://localhost` or use the [live demo](https://facemark-theta.vercel.app/). |
| Camera won't open                       | Grant camera permission in the browser's address-bar padlock.    |
| MTCNN never detects a face              | Increase lighting; lower `MTCNN_OPTS.minFaceSize` to `80`.       |
| Recognition confuses two people         | Lower `RECOGNITION_THRESHOLD` to `0.45`.                         |
| Recognition rejects the real user       | Raise `RECOGNITION_THRESHOLD` to `0.55` or retrain with more samples. |
| Voice not speaking                      | Toggle *Voice greeting* on; some browsers need one user click first. |
| Overlay text appears reversed           | Fixed in the latest version — refresh the page to get the update. |

---

## 🔒 Privacy

All processing happens on your device. No frames, descriptors or attendance
rows are ever transmitted anywhere. Clearing your browser storage removes
every registered user and every attendance record.

---

Built with ❤️ using MTCNN + face-api.js.
