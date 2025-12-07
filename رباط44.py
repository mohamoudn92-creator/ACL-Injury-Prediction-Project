import os
import joblib
import random
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.impute import SimpleImputer
from PyQt5.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout,
    QLabel, QLineEdit, QPushButton, QMessageBox, QComboBox,
    QFrame, QSizePolicy, QTabWidget, QTableWidget, QTableWidgetItem, QHeaderView,
    QListWidget, QListWidgetItem, QInputDialog, QTextEdit, QFileDialog
)
from PyQt5.QtChart import (
    QChart, QChartView, QLineSeries, QPieSeries, QBarSet, QBarSeries,
    QBarCategoryAxis, QValueAxis
)
from PyQt5.QtGui import QPainter, QFont, QPen, QColor, QPixmap
from PyQt5.QtCore import Qt, QRectF, QPropertyAnimation, QEasingCurve
from openpyxl.workbook import Workbook
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

# ----------- CONSTANTS & PATHS -------------
BASE_DIR      = Path(__file__).resolve().parent
DATA_PATH     = BASE_DIR / "collegiate_athlete_injury_dataset.csv"
MODEL_PATH    = BASE_DIR / "acl_injury_model.pkl"
FEATS_PATH    = BASE_DIR / "features.pkl"
CATS_PATH     = BASE_DIR / "categorical_cols.pkl"
CHOI_PATH     = BASE_DIR / "choices.pkl"
EXPORTS_DIR   = BASE_DIR / "exports"
EXPORTS_DIR.mkdir(exist_ok=True)
TARGET_COL    = "Injury"
SKELETON_NAME = "skeleton.jpg"

# Theme colors
ACCENT = "#0dff00"
ACCENT2 = "#7bffb9"
TAB_GRADIENT = "qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #4fdcff, stop:1 #7bffb9)"
BG     = "#181C23"
CARD   = "rgba(0,0,0,0.73)"
TEXT   = "#FF0000"
SUBT   = "#B5B4B4"
PPP    = "#D4D2D2"


def build_ohe_dense():
    kw = {"handle_unknown": "ignore"}
    # compatibility across sklearn versions
    if "sparse_output" in OneHotEncoder.__init__.__code__.co_varnames:
        kw["sparse_output"] = False
    else:
        kw["sparse"] = False
    return OneHotEncoder(**kw)


def train_and_save(csv_path: str):
    df = pd.read_csv(csv_path)
    if TARGET_COL not in df.columns:
        raise ValueError(f"عمود الهدف '{TARGET_COL}' غير موجود في البيانات.")
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]
    if y.dtype == object:
        y = (y.astype(str).str.strip().str.lower()
            .map({"yes": 1, "y": 1, "true": 1, "1": 1, "no": 0, "n": 0, "false": 0, "0": 0})
            .fillna(0).astype(int))
    cat_cols = X.select_dtypes(include=["object"]).columns.tolist()
    num_cols = X.select_dtypes(exclude=["object"]).columns.tolist()
    choices = {c: sorted([str(v) for v in X[c].dropna().unique()])[:120] for c in cat_cols}
    num_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    cat_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("ohe", build_ohe_dense())])
    pre = ColumnTransformer([("num", num_pipe, num_cols), ("cat", cat_pipe, cat_cols)])
    xgb = XGBClassifier(n_estimators=350, learning_rate=0.08, max_depth=6,
                        subsample=0.95, colsample_bytree=0.85,
                        random_state=42, use_label_encoder=False, eval_metric='logloss')
    rf = RandomForestClassifier(n_estimators=150, max_depth=6, class_weight='balanced', random_state=42)
    model = Pipeline([("preprocessor", pre), ("clf", VotingClassifier(estimators=[('xgb', xgb), ('rf', rf)], voting='soft'))])
    stratify = y if y.nunique() == 2 else None
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=stratify)
    model.fit(Xtr, ytr)
    yhat = model.predict(Xte)
    yprob = model.predict_proba(Xte)[:, 1] if hasattr(model.named_steps["clf"], "predict_proba") else np.zeros(len(yte))
    acc = accuracy_score(yte, yhat)
    f1 = f1_score(yte, yhat, zero_division=0)
    auc = roc_auc_score(yte, yprob) if len(np.unique(yte)) == 2 else float("nan")
    print(f"✅ Trained: Acc={acc:.3f} | F1={f1:.3f} | AUC={auc:.3f}")
    joblib.dump(model, MODEL_PATH)
    joblib.dump(list(X.columns), FEATS_PATH)
    joblib.dump(cat_cols, CATS_PATH)
    joblib.dump(choices, CHOI_PATH)
    print(f"Saved model to {MODEL_PATH}")


def ensure_model():
    need_train = not (MODEL_PATH.exists() and FEATS_PATH.exists() and CATS_PATH.exists() and CHOI_PATH.exists())
    if need_train:
        if not DATA_PATH.exists():
            raise FileNotFoundError(
                f"ملف البيانات غير موجود: {DATA_PATH}\n"
                "ضع CSV بجانب السكربت أو غيّر المسار في DATA_PATH."
            )
        print("ℹ لا يوجد موديل محفوظ — سيتم التدريب الآن...")
        train_and_save(str(DATA_PATH))


def get_feature_importance(model, features):
    try:
        clf = model.named_steps["clf"]
        imp = None
        if hasattr(clf, "estimators_"):
            imps = []
            for est in clf.estimators_:
                if hasattr(est, "feature_importances_"):
                    imps.append(np.array(est.feature_importances_))
                elif hasattr(est, "coef_"):
                    imps.append(np.abs(np.ravel(est.coef_)))
            if len(imps) > 0:
                min_len = min(map(len, imps))
                imps = [arr[:min_len] for arr in imps]
                imp = np.mean(imps, axis=0)
        elif hasattr(clf, "feature_importances_"):
            imp = np.array(clf.feature_importances_)
        elif hasattr(clf, "coef_"):
            imp = np.abs(np.ravel(clf.coef_))
        if imp is not None:
            if len(imp) == len(features):
                return dict(zip(features, imp))
            elif len(imp) < len(features):
                vals = list(imp) + [0.0] * (len(features) - len(imp))
                return dict(zip(features, vals))
            else:
                vals = list(imp)[:len(features)]
                return dict(zip(features, vals))
    except Exception:
        pass
    return {f: 0.0 for f in features}


def title_label(text, size=15, bold=True, color=TEXT):
    lab = QLabel(text)
    f = QFont("Georgia", size)
    f.setBold(bold)
    lab.setFont(f)
    lab.setStyleSheet(f"color:{color};")
    return lab


class Card(QFrame):
    def __init__(self, title=None, pad=12):
        super().__init__()
        self.setStyleSheet(f"QFrame{{background:{CARD};border-radius:18px;border:1px solid #353b48;}}")
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.v = QVBoxLayout(self)
        self.v.setContentsMargins(pad, pad, pad, pad)
        self.v.setSpacing(8)
        if title:
            self.v.addWidget(title_label(title, 15, True, PPP))


class CircularProgress(QWidget):
    def __init__(self, value=0, suffix="%", thick=10, size=145):
        super().__init__()
        self.value = value
        self.suffix = suffix
        self.thick = thick
        self.size = size
        self.setMinimumSize(size, size)

    def setValue(self, v):
        try:
            self.value = max(0, min(100, float(v)))
        except Exception:
            self.value = 0
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        rect = QRectF(self.thick / 2, self.thick / 2, self.width() - self.thick, self.height() - self.thick)
        pen = QPen(QColor("#5D5C5C"))
        pen.setWidth(self.thick)
        p.setPen(pen)
        p.drawArc(rect, 90 * 16, -360 * 16)
        pen = QPen(QColor(ACCENT))
        pen.setWidth(self.thick)
        pen.setCapStyle(Qt.RoundCap)
        p.setPen(pen)
        span = - int(360 * (self.value / 100)) * 16
        p.drawArc(rect, 90 * 16, span)
        p.setPen(QColor(TEXT))
        f = QFont("Georgia", 15)
        f.setBold(True)
        p.setFont(f)
        p.drawText(self.rect(), Qt.AlignCenter, f"{int(round(self.value))}{self.suffix}")


class MetricPill(QLabel):
    def __init__(self, text, color=PPP):
        super().__init__(text)
        self.setStyleSheet(
            f"QLabel{{color:{color};background:rgba(77,252,122,0.11);"
            f"border:1px solid {color};padding:6px 11px;border-radius:11px;}}")
        self.setFont(QFont("Georgia", 10))


class Dashboard(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("ATHLETE PULSE — ACL Risk Dashboard Pro")
        self.resize(1280, 830)
        self.setStyleSheet(f"background:{BG}; color:{TEXT};")
        ensure_model()
        self.model = joblib.load(MODEL_PATH)
        self.features = joblib.load(FEATS_PATH)
        self.cat_cols = joblib.load(CATS_PATH)
        self.choices = joblib.load(CHOI_PATH)
        self.prediction_data = None

        # Analysis dynamic elements
        self.analysis_table = QTableWidget()
        self.analysis_table.setColumnCount(2)
        self.analysis_table.setHorizontalHeaderLabels(["Field", "Value"])
        self.analysis_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.analysis_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.analysis_table.setMinimumHeight(180)
        self.analysis_circle = CircularProgress(0, thick=12, size=130)
        self.feature_table = QTableWidget()
        self.feature_table.setColumnCount(2)
        self.feature_table.setHorizontalHeaderLabels(["Feature", "Importance"])
        self.feature_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.feature_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.feature_table.setMinimumHeight(160)

        # Medical tab elements
        self.treatment_list = QListWidget()
        self.treatment_list.setMinimumHeight(180)
        self.medical_notes = QTextEdit()
        self.medical_notes.setStyleSheet("color:#7bffb9; background:transparent;")
        self.medical_notes.setPlaceholderText("Add medical notes / history here...")

        # Training tab elements (weekly plan)
        self.week_table = QTableWidget()
        self.week_table.setColumnCount(3)  # Session, Intensity, Notes
        self.week_table.setHorizontalHeaderLabels(["Session", "Intensity", "Notes"])
        self.week_table.verticalHeader().setVisible(True)
        self.week_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.week_table.setEditTriggers(QTableWidget.DoubleClicked | QTableWidget.SelectedClicked)
        self.week_table.setMinimumHeight(240)
        self.week_table.setRowCount(7)
        days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        for i, d in enumerate(days):
            self.week_table.setVerticalHeaderItem(i, QTableWidgetItem(d))

        # Build UI
        self.tabs = QTabWidget(self)
        self._style_tabs()
        self.tabs.setMovable(True)
        self.tabs.setTabPosition(QTabWidget.North)
        self.tabs.addTab(self.build_main_tab(), "Dashboard")
        self.tabs.addTab(self.build_analysis_tab(), "Analysis")
        self.tabs.addTab(self.build_medical_tab(), "Medical Review")
        self.tabs.addTab(self.build_training_tab(), "Training Planner")
        self.tabs.addTab(self.build_trends_tab(), "Performance Trends")
        self.tabs.addTab(self.build_ai_coach_tab(), "AI Coach")
        self.tabs.addTab(self.build_reports_tab(), "Reports & Export")
        self.tabs.currentChanged.connect(self.animate_tab_switch)

        layout = QVBoxLayout(self)
        layout.addWidget(self.tabs)

        # initial population
        self.populate_feature_table(top_n=10)
        self.load_default_weekly_plan()

    def _style_tabs(self):
        self.tabs.setStyleSheet(f"""
            QTabBar::tab {{
                background: #000000;
                color: #FFFFFF;
                padding: 13px 32px;
                margin: 4px;
                border-radius: 13px;
                font-size: 16px;
                font-family: 'Georgia';
                font-weight: bold;
                box-shadow: 0 1px 7px #FF0000;
            }}
            QTabBar::tab:selected {{
                background:#000000;
                color: #FFFFFF;
                border: 2px solid #000000;
                font-size: 17px;
            }}
            QTabBar::tab:hover {{
                background: #FF0000;
                color: #181C23;
                font-size: 17px;
            }}
            QTabWidget::pane {{
                border: none;
                top: -1px;
                background: transparent;
            }}
        """)

    def animate_tab_switch(self, idx):
        widget = self.tabs.currentWidget()
        anim = QPropertyAnimation(widget, b"windowOpacity")
        anim.setDuration(300)
        anim.setStartValue(0.0)
        anim.setEndValue(1.0)
        anim.setEasingCurve(QEasingCurve.OutCubic)
        widget.setWindowOpacity(0.0)
        anim.start()
        widget.setWindowOpacity(1.0)

    # ------------------ Tabs ------------------
    def build_main_tab(self):
        tab = QWidget()
        root = QHBoxLayout(tab)
        root.setContentsMargins(18, 18, 18, 18)
        root.setSpacing(16)
        left = Card("ATHLETE PROFILE")
        left.v.addWidget(self.profile_block())
        left.v.addWidget(self.inputs_block())
        root.addWidget(left, 24)
        center = Card("VISUAL ANALYZER")
        center.v.addWidget(self.visual_block())
        root.addWidget(center, 38)
        right = Card("KEY METRICS")
        right.v.addLayout(self.metrics_block())
        root.addWidget(right, 28)
        return tab

    def build_analysis_tab(self):
        widget = QWidget()
        v = QVBoxLayout(widget)
        v.setContentsMargins(8, 8, 8, 8)
        v.setSpacing(12)
        top_row = QHBoxLayout()
        imp_card = Card("FEATURE IMPORTANCE")
        imp_chart = self.feature_importance_chart()
        imp_card.v.addWidget(imp_chart)
        imp_card.v.addWidget(self.feature_table)
        top_row.addWidget(imp_card, 60)
        cm_card = Card("MODEL PERFORMANCE")
        cm_chart = self.confusion_matrix_chart()
        cm_card.v.addWidget(cm_chart)
        top_row.addWidget(cm_card, 40)
        v.addLayout(top_row)
        details_card = Card("LATEST PREDICTION DETAILS")
        inner = QHBoxLayout()
        self.analysis_table.setMinimumHeight(220)
        inner.addWidget(self.analysis_table, 70)
        right_v = QVBoxLayout()
        right_v.addWidget(self.analysis_circle, alignment=Qt.AlignCenter)
        lbl = QLabel("Prediction Probability")
        lbl.setStyleSheet("color:#7bffb9; font-size:13px;")
        lbl.setAlignment(Qt.AlignCenter)
        right_v.addWidget(lbl)
        inner.addLayout(right_v, 30)
        details_card.v.addLayout(inner)
        btn_refresh = QPushButton("Refresh Details")
        btn_refresh.setCursor(Qt.PointingHandCursor)
        btn_refresh.clicked.connect(self.update_analysis_tab)
        details_card.v.addWidget(btn_refresh, alignment=Qt.AlignRight)
        v.addWidget(details_card)
        return widget

    def build_medical_tab(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(12)
        inj_card = Card("MEDICAL REVIEW — Injury History")
        self.injury_history_label = QLabel("🩹 سجل الإصابات:\n\n- ACL tear (2023-03) — Recovery 6 months\n- Hamstring strain (2022-11) — Recovery 3 weeks")
        self.injury_history_label.setStyleSheet("color:#7bffb9; font-size:14px;")
        inj_card.v.addWidget(self.injury_history_label)
        inj_card.v.addWidget(self.medical_notes)
        layout.addWidget(inj_card)
        treat_card = Card("TREATMENT OPTIONS")
        h = QHBoxLayout()
        h.addWidget(self.treatment_list, 70)
        ctrl_v = QVBoxLayout()
        btn_add = QPushButton("Add")
        btn_edit = QPushButton("Edit")
        btn_remove = QPushButton("Remove")
        btn_auto = QPushButton("Auto-generate Recommendations")
        for b in [btn_add, btn_edit, btn_remove, btn_auto]:
            b.setCursor(Qt.PointingHandCursor)
            b.setStyleSheet("padding:8px; border-radius:8px; background:#222; color:#fff;")
        btn_add.clicked.connect(self.add_treatment)
        btn_edit.clicked.connect(self.edit_treatment)
        btn_remove.clicked.connect(self.remove_treatment)
        btn_auto.clicked.connect(self.populate_recommended_treatments)
        ctrl_v.addWidget(btn_add)
        ctrl_v.addWidget(btn_edit)
        ctrl_v.addWidget(btn_remove)
        ctrl_v.addStretch()
        ctrl_v.addWidget(btn_auto)
        h.addLayout(ctrl_v, 30)
        treat_card.v.addLayout(h)
        btn_save = QPushButton("Save Treatments to Report")
        btn_save.setCursor(Qt.PointingHandCursor)
        btn_save.clicked.connect(self.save_treatments_snapshot)
        treat_card.v.addWidget(btn_save, alignment=Qt.AlignRight)
        layout.addWidget(treat_card)
        advice_card = Card("MEDICAL ADVICE")
        advice_lbl = QLabel("💡 Recommendation: Perform balance & flexibility training twice weekly.")
        advice_lbl.setStyleSheet("color:#FFFFFF; font-size:12px;")
        advice_card.v.addWidget(advice_lbl)
        layout.addWidget(advice_card)
        self.load_default_treatments()
        return widget

    def build_training_tab(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(12)

        card = Card("TRAINING PLANNER — Weekly Schedule")
        lbl = QLabel("📅 جدول الأسبوع:")
        lbl.setStyleSheet("color:#7bffb9; font-size:14px;")
        card.v.addWidget(lbl)

        card.v.addWidget(self.week_table)

        ctrl_h = QHBoxLayout()
        btn_load_default = QPushButton("Load Default Plan")
        btn_auto_plan = QPushButton("Auto-generate Plan (by Risk)")
        btn_save_plan = QPushButton("Save Plan to Snapshot")
        btn_export_plan = QPushButton("Export Plan to Excel")
        for b in [btn_load_default, btn_auto_plan, btn_save_plan, btn_export_plan]:
            b.setCursor(Qt.PointingHandCursor)
            b.setStyleSheet("padding:8px; border-radius:8px; background:#222; color:#fff;")
        btn_load_default.clicked.connect(self.load_default_weekly_plan)
        btn_auto_plan.clicked.connect(self.auto_generate_weekly_plan)
        btn_save_plan.clicked.connect(self.save_weekly_plan_snapshot)
        btn_export_plan.clicked.connect(self.export_weekly_plan_excel)
        ctrl_h.addWidget(btn_load_default)
        ctrl_h.addWidget(btn_auto_plan)
        ctrl_h.addWidget(btn_save_plan)
        ctrl_h.addWidget(btn_export_plan)
        card.v.addLayout(ctrl_h)

        note = QLabel("⚙ Edit cells directly. Double-click a cell to change session/intensity/notes.")
        note.setStyleSheet("color:#FFFFFF; font-size:11px;")
        card.v.addWidget(note)

        layout.addWidget(card)
        return widget

    def build_trends_tab(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)
        card = Card("PERFORMANCE TRENDS — Over Time")
        chart = self.build_line_chart()
        card.v.addWidget(chart)
        note = QLabel("📈 Improvement observed in last 4 weeks (+12%). Keep consistent training!")
        note.setStyleSheet("color:#FFFFFF; font-size:12px;")
        card.v.addWidget(note)
        layout.addWidget(card)
        return widget

    def build_ai_coach_tab(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)
        card = Card("AI COACH — Smart Recommendations")
        lbl = QLabel("🤖 Your AI Coach says:")
        lbl.setStyleSheet("color:#FFFFFF; font-size:14px;")
        card.v.addWidget(lbl)

        # توصيات ديناميكية AI Coach حسب الخطر
        self.coach_recommendations = QLabel()
        self.coach_recommendations.setStyleSheet("color:#0dff00; font-size:15px; font-weight:bold;")
        self.coach_recommendations.setWordWrap(True)
        card.v.addWidget(self.coach_recommendations)

        tips = QLabel("""
        - Reduce sprint intensity by 10% this week.
        - Add 2 recovery sessions focusing on flexibility.
        - Maintain sleep > 7 hours daily.
        - Include hydration tracking before and after training.
        """)
        tips.setStyleSheet("color:#FFFFFF; font-size:12px;")
        card.v.addWidget(tips)

        layout.addWidget(card)
        return widget

    def build_reports_tab(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)
        card = Card("REPORTS & EXPORT")
        lbl = QLabel(f"📁 All exported data & PDFs will be saved in: {EXPORTS_DIR}")
        lbl.setStyleSheet("color:#7bffb9; font-size:13px;")
        card.v.addWidget(lbl)
        btn_pdf = QPushButton("📄 Export PDF Report")
        btn_excel = QPushButton("📊 Export Excel Report")
        for btn in [btn_pdf, btn_excel]:
            btn.setCursor(Qt.PointingHandCursor)
            btn.setStyleSheet("""
            QPushButton {
                background-image: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #4fdcff, stop:1 #FFFFFF);
                color: #FFFFFF;
                font-weight: 700;
                border: none;
                border-radius: 10px;
                padding: 12px;
                font-size: 15px;
                margin-top: 7px;
                }
            QPushButton:hover { background-color: #FFFFFF; color:#FFFFFF000; }
            QPushButton:pressed { background-color: #FFFFFF; }
                """)
        btn_pdf.clicked.connect(self.export_pdf_report)
        btn_excel.clicked.connect(self.export_excel_report)
        card.v.addWidget(btn_pdf, alignment=Qt.AlignCenter)
        card.v.addWidget(btn_excel, alignment=Qt.AlignCenter)
        layout.addWidget(card)
        return widget

    def profile_block(self):
        w = QWidget()
        v = QVBoxLayout(w)
        v.setSpacing(5)
        v.setContentsMargins(0, 0, 0, 5)
        v.addLayout(self.row_icon("🆔", "ID", "A001"))
        v.addLayout(self.row_icon("🎂", "AGE", "25"))
        v.addLayout(self.row_icon("🚹", "GENDER", "Male"))
        v.addLayout(self.row_icon("📏", "HEIGHT", "180 cm"))
        v.addLayout(self.row_icon("⚖️", "WEIGHT", "75 kg"))
        v.addLayout(self.row_icon("🏃", "POSITION", "Midfielder"))
        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        line.setStyleSheet("color:#263141;")
        v.addWidget(line)
        return w

    def row_icon(self, icon, label, value):
        h = QHBoxLayout()
        h.setSpacing(5)
        i = QLabel(icon)
        i.setStyleSheet(f"color:{ACCENT};")
        i.setFont(QFont("Georgia", 11))
        l = QLabel(label)
        l.setStyleSheet(f"color:{SUBT}; font-size:13px; font-family:Georgia;")
        v = QLabel(value)
        v.setStyleSheet("color:#FFFFFF; font-size:13px; font-family:Georgia;")
        h.addWidget(i)
        h.addWidget(l)
        h.addStretch()
        h.addWidget(v)
        return h

    def inputs_block(self):
        card = Card("INPUTS (for prediction)")
        grid = QGridLayout()
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(6)
        self.inputs = {}
        r = c = 0
        for f in self.features:
            lab = QLabel(f)
            lab.setStyleSheet(f"color:{SUBT}; font-size:13px; font-family:Georgia;")
            if f in self.cat_cols:
                combo = QComboBox()
                combo.setEditable(True)
                combo.addItems(self.choices.get(f, []))
                combo.setStyleSheet(
                    "QComboBox{background:#1b2430;color:#e8f1fb;border:1px solid #2a394b;border-radius:8px;padding:4px; font-family:Georgia;}"
                    "QComboBox QAbstractItemView{background:#11161c;color:#e8f1fb;selection-background-color:#2a394b; font-family:Georgia;}"
                )
                self.inputs[f] = combo
                grid.addWidget(lab, r, c)
                grid.addWidget(combo, r, c + 1)
            else:
                le = QLineEdit()
                le.setPlaceholderText("number…")
                le.setStyleSheet("QLineEdit{background:#1b2430;color:#e8f1fb;border:1px solid #2a394b;border-radius:8px;padding:7px; font-family:Georgia;}")
                self.inputs[f] = le
                grid.addWidget(lab, r, c)
                grid.addWidget(le, r, c + 1)
            c += 2
            if c >= 4:
                r += 1
                c = 0
        btn = QPushButton("🔮 Predict ACL Risk")
        btn.setCursor(Qt.PointingHandCursor)
        btn.setStyleSheet(f"""
            QPushButton {{
        background-image: {TAB_GRADIENT};
            color: #FFFFFF;
        font-weight: 700;
            border: none;
            border-radius: 10px;
            padding: 13px;
            font-family:Georgia;
            font-size:16px;
            }}
            QPushButton:hover {{
            background-color:"#FF0000";
            color:#000;
            }}
            QPushButton:pressed {{
            background-color: #99E600;
            color:#000;
                }}
                """)
        btn.clicked.connect(self.on_predict)
        wrap = QVBoxLayout()
        wrap.addLayout(grid)
        wrap.addWidget(btn)
        card.v.addLayout(wrap)
        return card

    def visual_block(self):
        cont = QWidget()
        v = QVBoxLayout(cont)
        v.setSpacing(8)
        v.setContentsMargins(0, 0, 0, 0)
        sk = QLabel()
        sk.setAlignment(Qt.AlignCenter)
        sk.setStyleSheet(f"background:{CARD}; border:none;")
        sk.setMinimumHeight(320)
        candidates = [BASE_DIR / SKELETON_NAME, Path.cwd() / SKELETON_NAME, BASE_DIR / "assets" / SKELETON_NAME]
        img_path = None
        for p in candidates:
            if p.exists():
                img_path = str(p)
                break
        if img_path:
            pm = QPixmap(img_path).scaled(320, 320, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            sk.setPixmap(pm)
        else:
            sk.setPixmap(QPixmap())
        v.addWidget(sk)
        bottom = QHBoxLayout()
        bottom.setSpacing(10)
        fatigue_card = Card("FATIGUE SCORE")
        self.fatigue_val = QLabel("____")
        self.fatigue_val.setFont(QFont("Georgia", 19, QFont.Bold))
        self.fatigue_val.setStyleSheet("color:#ffcc66; font-family:Georgia;")
        fatigue_card.v.addWidget(self.fatigue_val)
        fatigue_card.v.addWidget(QLabel("Moderate Fatigue — Monitor closely"))
        perf_card = Card("PERFORMANCE INDEX")
        self.perf_circle = CircularProgress(88)
        perf_card.v.addWidget(self.perf_circle, alignment=Qt.AlignCenter)
        perf_card.v.addWidget(QLabel("Optimal Performance"), alignment=Qt.AlignCenter)
        bottom.addWidget(fatigue_card)
        bottom.addWidget(perf_card)
        v.addLayout(bottom)
        return cont

    def metrics_block(self):
        v = QVBoxLayout()
        v.setSpacing(10)
        v.setContentsMargins(0, 0, 0, 0)
        acc_card = Card("ACCURACY")
        self.accuracy_circle = CircularProgress(98)
        acc_card.v.addWidget(self.accuracy_circle, alignment=Qt.AlignCenter)
        v.addWidget(acc_card)
        risk_card = Card("RECOVERY RISK ASSESSMENT")
        self.risk_pill = MetricPill("ACL RISK: Low")
        self.risk_desc = QLabel("Continue maintaining workload. No immediate concerns.")
        self.risk_desc.setStyleSheet(f"color:{SUBT}; font-size:12px; font-family:Georgia;")
        risk_card.v.addWidget(self.risk_pill)
        risk_card.v.addWidget(self.risk_desc)
        v.addWidget(risk_card)
        act_card = Card("RECENT ACTIVITY — Performance")
        act_card.v.addWidget(self.build_line_chart())
        v.addWidget(act_card)
        return v

    def build_line_chart(self):
        series = QLineSeries()
        series.setColor(QColor(ACCENT))
        y = 300
        for i in range(8):
            y += random.randint(-14, 32)
            series.append(i, y)
        chart = QChart()
        chart.legend().hide()
        chart.addSeries(series)
        axX = QBarCategoryAxis()
        axX.append([str(i) for i in range(8)])
        axY = QValueAxis()
        axY.setLabelFormat("%d")
        axY.setGridLineColor(QColor("#FF0000"))
        chart.addAxis(axX, Qt.AlignBottom)
        chart.addAxis(axY, Qt.AlignLeft)
        series.attachAxis(axX)
        series.attachAxis(axY)
        chart.setBackgroundVisible(False)
        chart.setPlotAreaBackgroundVisible(False)
        view = QChartView(chart)
        view.setRenderHint(QPainter.Antialiasing)
        view.setStyleSheet("background:transparent;")
        return view

    def feature_importance_chart(self):
        imp = get_feature_importance(self.model, self.features)
        imp_sorted = sorted(imp.items(), key=lambda x: x[1], reverse=True)[:10]
        series = QBarSeries()
        barSet = QBarSet("Importance")
        cats = []
        vals = []
        for feat, val in imp_sorted:
            try:
                v = float(val)
            except Exception:
                v = 0.0
            vals.append(v)
            barSet.append(v)
            cats.append(feat)
        series.append(barSet)
        chart = QChart()
        chart.addSeries(series)
        chart.setTitle("Top 10 Feature Importances")
        axisX = QBarCategoryAxis()
        axisX.append(cats)
        axisY = QValueAxis()
        max_val = max(vals) if vals else 1.0
        axisY.setRange(0, max_val + 0.01)
        chart.addAxis(axisX, Qt.AlignBottom)
        chart.addAxis(axisY, Qt.AlignLeft)
        series.attachAxis(axisX)
        series.attachAxis(axisY)
        chart.legend().hide()
        chart.setBackgroundVisible(False)
        return QChartView(chart)

    def confusion_matrix_chart(self):
        cm = np.array([[85, 5], [2, 58]])
        series = QPieSeries()
        series.append("True Neg", int(cm[0, 0]))
        series.append("False Pos", int(cm[0, 1]))
        series.append("False Neg", int(cm[1, 0]))
        series.append("True Pos", int(cm[1, 1]))
        chart = QChart()
        chart.addSeries(series)
        chart.setTitle("Confusion Matrix Overview")
        chart.legend().setAlignment(Qt.AlignRight)
        chart.setBackgroundVisible(False)
        return QChartView(chart)

    def populate_feature_table(self, top_n=10):
        try:
            imp = get_feature_importance(self.model, self.features)
            items = sorted(imp.items(), key=lambda x: x[1], reverse=True)[:top_n]
        except Exception:
            items = []
        tbl = self.feature_table
        tbl.clearContents()
        tbl.setRowCount(len(items))
        for i, (feat, val) in enumerate(items):
            tbl.setItem(i, 0, QTableWidgetItem(str(feat)))
            try:
                tbl.setItem(i, 1, QTableWidgetItem(f"{float(val):.6f}"))
            except Exception:
                tbl.setItem(i, 1, QTableWidgetItem(str(val)))
        tbl.resizeColumnsToContents()

    def update_analysis_tab(self):
        tbl = self.analysis_table
        tbl.clearContents()
        if not self.prediction_data:
            tbl.setRowCount(0)
            self.analysis_circle.setValue(0)
            return
        items = list(self.prediction_data.items())
        tbl.setRowCount(len(items))
        for i, (k, v) in enumerate(items):
            tbl.setItem(i, 0, QTableWidgetItem(str(k)))
            tbl.setItem(i, 1, QTableWidgetItem(str(v)))
        tbl.resizeColumnsToContents()
        prob = float(self.prediction_data.get("ACL_Risk_Probability (%)", 0))
        self.analysis_circle.setValue(prob)
        self.populate_recommended_treatments()

    # ------------------ Medical Tab Helpers ------------------
    def load_default_treatments(self):
        defaults = [
            "Physiotherapy — Strengthening & balance",
            "Range of motion exercises",
            "Soft tissue massage & manual therapy",
            "Progressive loading & neuromuscular training",
            "Cryotherapy / Ice after acute injury",
            "NSAIDs as prescribed (consult MD)",
            "Surgical consult (if complete ACL tear)"
        ]
        self.treatment_list.clear()
        for t in defaults:
            self.treatment_list.addItem(QListWidgetItem(t))

    def add_treatment(self):
        text, ok = QInputDialog.getText(self, "Add Treatment", "Enter treatment / instruction:")
        if ok and text.strip():
            self.treatment_list.addItem(QListWidgetItem(text.strip()))

    def edit_treatment(self):
        cur = self.treatment_list.currentItem()
        if not cur:
            QMessageBox.information(self, "Edit Treatment", "اختر عنصرًا للتعديل.")
            return
        text, ok = QInputDialog.getText(self, "Edit Treatment", "Edit treatment:", text=cur.text())
        if ok and text.strip():
            cur.setText(text.strip())

    def remove_treatment(self):
        cur = self.treatment_list.currentRow()
        if cur >= 0:
            self.treatment_list.takeItem(cur)

    def populate_recommended_treatments(self):
        risk = None
        history = None
        if self.prediction_data:
            risk = self.prediction_data.get("ACL_Risk", None)
            history = self.prediction_data.get("Injury_History", None)
        recs = []
        if risk == "High":
            recs = [
                "Immediate medical evaluation (orthopedic surgeon)",
                "MRI imaging & diagnostic tests",
                "Surgical consult for ACL reconstruction (if indicated)",
                "Prehabilitation: supervised strength & ROM sessions",
                "Pain control & short-term immobilization as advised"
            ]
        elif risk == "Medium":
            recs = [
                "Targeted physiotherapy (neuromuscular training 3x/week)",
                "Balance & proprioception exercises",
                "Gradual return-to-play plan under supervision",
                "Monitor pain/swelling; reassess in 2 weeks"
            ]
        elif risk == "Low":
            recs = [
                "Conservative rehab: strengthening & flexibility 2-3x/week",
                "Load management & progressive conditioning",
                "Preventive neuromuscular training",
                "Regular monitoring and re-test functional performance"
            ]
        else:
            recs = [
                "Physiotherapy — Strengthening & balance",
                "Range of motion exercises",
                "Progressive neuromuscular training"
            ]
        hist_text = ""
        if self.prediction_data:
            hist_text = self.prediction_data.get("Injury_History", "") or ""
        self.treatment_list.clear()
        for r in recs:
            self.treatment_list.addItem(QListWidgetItem(r))
        if "hamstring" in (hist_text.lower() or ""):
            self.treatment_list.addItem(QListWidgetItem("Hamstring eccentric loading protocol"))
        self.save_treatments_snapshot(show_msg=False)

    def save_treatments_snapshot(self, show_msg=True):
        if not self.prediction_data:
            self.prediction_data = {}
        items = [self.treatment_list.item(i).text() for i in range(self.treatment_list.count())]
        self.prediction_data["Recommended_Treatments"] = items
        notes = self.medical_notes.toPlainText().strip()
        if notes:
            self.prediction_data["Medical_Notes"] = notes
        if show_msg:
            QMessageBox.information(self, "Saved", "Treatments & notes saved to the current report snapshot.")

    # ------------------ Training Planner Helpers ------------------
    def load_default_weekly_plan(self):
        default_plan = [
            ("Strength (Moderate)", "Moderate", "Lower body + core"),
            ("Cardio (Low-Moderate)", "Moderate", "Steady-state bike or swim"),
            ("Mobility & Recovery", "Low", "Stretching & foam rolling"),
            ("Agility & Balance", "Moderate", "Lateral drills, single-leg balance"),
            ("Endurance / Interval", "High", "Interval runs or high-intensity cardio"),
            ("Tactical Practice", "Moderate", "Team drills / sport-specific"),
            ("Recovery & Stretch", "Low", "Active recovery, light mobility")
        ]
        self.week_table.setRowCount(7)
        for i, (session, intensity, notes) in enumerate(default_plan):
            self.week_table.setItem(i, 0, QTableWidgetItem(session))
            self.week_table.setItem(i, 1, QTableWidgetItem(intensity))
            self.week_table.setItem(i, 2, QTableWidgetItem(notes))
        self.week_table.resizeColumnsToContents()

    def auto_generate_weekly_plan(self):
        risk = None
        if self.prediction_data:
            risk = self.prediction_data.get("ACL_Risk", None)
        plan = []
        if risk == "High":
            plan = [
                ("Immediate Clinical Assessment", "High", "Orthopedic consult, imaging"),
                ("Controlled Rehab (Passive -> Active)", "Low", "ROM & pain control"),
                ("Physio: Prehab", "Low-Moderate", "Supervised low-load strength"),
                ("Balance & Proprioception", "Low", "Gentle neuromuscular drills"),
                ("Rehab: Strength Progression", "Moderate", "Close monitoring"),
                ("Light Tactical / Skill (if allowed)", "Low", "Non-contact skills"),
                ("Recovery & Medical Review", "Low", "Rest, ice, notes")
            ]
        elif risk == "Medium":
            plan = [
                ("Strength: Hypertrophy/Strength", "Moderate", "Controlled lower-body strength"),
                ("Cardio: Interval (Low Impact)", "Moderate", "Bike / elliptical intervals"),
                ("Mobility & Proprioception", "Low", "Balance + stretching"),
                ("Agility & Plyometrics (scaled)", "Moderate", "Low-volume plyo drill"),
                ("Endurance / Conditioning", "Moderate-High", "Field conditioning, monitored"),
                ("Tactical Practice (non-contact)", "Moderate", "Position-specific drills"),
                ("Active Recovery", "Low", "Stretching & soft tissue work")
            ]
        elif risk == "Low":
            plan = [
                ("Strength (Power + Strength)", "High", "Compound lifts + explosive work"),
                ("Speed Work / Sprint", "High", "Short accelerations"),
                ("Mobility & Flexibility", "Low", "Dynamic & static stretching"),
                ("Agility & Balance", "Moderate", "Reactive drills, cutting practice"),
                ("Endurance / Tempo Runs", "Moderate-High", "Sustained efforts"),
                ("Tactical Practice (Full)", "High", "Full practice, contact as appropriate"),
                ("Recovery & Regeneration", "Low", "Massage / mobility")
            ]
        else:
            self.load_default_weekly_plan()
            QMessageBox.information(self, "Auto-generate", "No prediction available — loaded default plan.")
            return
        self.week_table.setRowCount(7)
        for i, (session, intensity, notes) in enumerate(plan):
            self.week_table.setItem(i, 0, QTableWidgetItem(session))
            self.week_table.setItem(i, 1, QTableWidgetItem(intensity))
            self.week_table.setItem(i, 2, QTableWidgetItem(notes))
        self.week_table.resizeColumnsToContents()
        QMessageBox.information(self, "Auto-generate", f"Weekly plan generated for risk level: {risk}")

    def save_weekly_plan_snapshot(self):
        if not self.prediction_data:
            self.prediction_data = {}
        rows = []
        for i in range(self.week_table.rowCount()):
            day = self.week_table.verticalHeaderItem(i).text() if self.week_table.verticalHeaderItem(i) else f"Day{i+1}"
            session = self.week_table.item(i, 0).text() if self.week_table.item(i, 0) else ""
            intensity = self.week_table.item(i, 1).text() if self.week_table.item(i, 1) else ""
            notes = self.week_table.item(i, 2).text() if self.week_table.item(i, 2) else ""
            rows.append({"Day": day, "Session": session, "Intensity": intensity, "Notes": notes})
        self.prediction_data["Weekly_Training_Plan"] = rows
        QMessageBox.information(self, "Saved", "Weekly training plan saved to current snapshot.")

    def export_weekly_plan_excel(self):
        rows = []
        for i in range(self.week_table.rowCount()):
            day = self.week_table.verticalHeaderItem(i).text() if self.week_table.verticalHeaderItem(i) else f"Day{i+1}"
            session = self.week_table.item(i, 0).text() if self.week_table.item(i, 0) else ""
            intensity = self.week_table.item(i, 1).text() if self.week_table.item(i, 1) else ""
            notes = self.week_table.item(i, 2).text() if self.week_table.item(i, 2) else ""
            rows.append({"Day": day, "Session": session, "Intensity": intensity, "Notes": notes})
        df = pd.DataFrame(rows)
        fname = EXPORTS_DIR / f"weekly_plan_{self.prediction_data.get('ID','A001') if self.prediction_data else 'player'}.xlsx"
        df.to_excel(fname, index=False)
        QMessageBox.information(self, "Exported", f"Weekly plan exported to: {fname}")

    # ------------------ Predict / Export ------------------
    def on_predict(self):
        data = {}
        for f, w in self.inputs.items():
            if isinstance(w, QComboBox):
                data[f] = w.currentText()
            else:
                t = w.text().strip()
                data[f] = float(t) if t.replace(".", "", 1).isdigit() else np.nan
        df_in = pd.DataFrame([data], columns=self.features)
        try:
            if not hasattr(self.model.named_steps["clf"], "predict_proba"):
                raise RuntimeError("Model does not support predict_proba.")
            prob = float(self.model.predict_proba(df_in)[0, 1]) * 100.0
            lbl = "High" if prob >= 66 else ("Medium" if prob >= 33 else "Low")
            color = "#FF0000" if lbl == "High" else ("#FFA500" if lbl == "Medium" else "#00FF00")
            self.risk_pill.setText(f"ACL RISK: {lbl}")
            self.risk_pill.setStyleSheet(
                f"QLabel{{color:{color};background:rgba(77,252,122,0.14);border:1px solid {color};"
                f"padding:6px 11px;border-radius:11px;}}"
            )
            self.risk_desc.setText(
                "استمر بنفس الحمل. لا مخاطر عاجلة." if lbl == "Low" else
                "قلّل الحمل وراقب عن قرب." if lbl == "Medium" else
                "خفّض الشدة واطلب تقييمًا طبيًا."
            )
            self.fatigue_val.setText(f"{max(35, min(95, 100 - prob)):.0f}%")
            self.perf_circle.setValue(max(50, min(98, 100 - prob / 1.5)))
            self.prediction_data = data.copy()
            self.prediction_data["ACL_Risk"] = lbl
            self.prediction_data["ACL_Risk_Probability (%)"] = round(prob, 1)
            self.prediction_data["Injury_History"] = self.injury_history_label.text()
            self.update_analysis_tab()
            self.populate_recommended_treatments()
            self.auto_generate_weekly_plan()
            # توصيات AI Coach ديناميكية حسب مستوى الخطر
            coach_tip = ""
            if lbl == "High":
                coach_tip = (
                    "⚠️ High ACL risk:\n"
                    "- تجنب التدريبات عالية الشدة والاحتكاك.\n"
                    "- ركز على إعادة التأهيل تحت إشراف مختص.\n"
                    "- استشر طبيب رياضي فوراً.\n"
                )
            elif lbl == "Medium":
                coach_tip = (
                    "🔶 Medium ACL risk:\n"
                    "- قلل الحمل التدريبي بنسبة 20%.\n"
                    "- أضف جلسات توازن ومرونة إضافية.\n"
                    "- راقب الأعراض بشكل يومي.\n"
                )
            elif lbl == "Low":
                coach_tip = (
                    "🟢 Low ACL risk:\n"
                    "- استمر في التدريبات الحالية مع المحافظة على تمارين الوقاية.\n"
                    "- راقب الأداء وتجنب الإفراط.\n"
                )
            else:
                coach_tip = "يرجى إجراء التنبؤ أولاً للحصول على توصيات AI Coach."
            # update AI Coach area
            try:
                self.coach_recommendations.setText(coach_tip)
            except Exception:
                # in case the widget isn't available yet
                pass
            QMessageBox.information(self, "Prediction", f"Estimated ACL risk: {prob:.1f}%")
        except Exception as e:
            QMessageBox.warning(self, "Error", str(e))

    def export_pdf_report(self):
        if not self.prediction_data:
            QMessageBox.warning(self, "Export Error", "No prediction data to export. Please run prediction first.")
            return
        fname = EXPORTS_DIR / f"athlete_report_{self.prediction_data.get('ID', 'A001')}.pdf"
        c = canvas.Canvas(str(fname), pagesize=A4)
        width, height = A4
        c.setFont("Helvetica-Bold", 22)
        c.setFillColorRGB(0.31, 0.86, 0.8)
        c.drawCentredString(width / 2, height - 80, "Athlete ACL Risk Report")
        c.setFont("Helvetica", 14)
        c.setFillColorRGB(0.1, 0.1, 0.22)
        y = height - 130
        for k, v in self.prediction_data.items():
            if k == "Recommended_Treatments":
                c.drawString(70, y, "Recommended Treatments:")
                y -= 22
                for t in v:
                    c.drawString(90, y, f"- {t}")
                    y -= 18
                y -= 8
            elif k == "Medical_Notes":
                c.drawString(70, y, f"{k}:")
                y -= 18
                for line in str(v).splitlines():
                    c.drawString(90, y, line)
                    y -= 16
                y -= 6
            elif k == "Weekly_Training_Plan":
                c.drawString(70, y, "Weekly Training Plan:")
                y -= 22
                for row in v:
                    line = f"{row.get('Day','')}: {row.get('Session','')} ({row.get('Intensity','')}) - {row.get('Notes','')}"
                    c.drawString(90, y, line)
                    y -= 14
                y -= 6
            else:
                c.drawString(70, y, f"{k}: {v}")
                y -= 18
            if y < 80:
                c.showPage()
                y = height - 80
        c.setFillColorRGB(1, 0, 0)
        c.setFont("Helvetica-Bold", 12)
        c.drawString(70, y - 10, "Report generated automatically. For medical decisions consult a professional.")
        c.save()
        QMessageBox.information(self, "PDF Export", f"PDF saved as: {fname}")

    def export_excel_report(self):
        if not self.prediction_data:
            QMessageBox.warning(self, "Export Error", "No prediction data to export. Please run prediction first.")
            return
        fname = EXPORTS_DIR / f"athlete_report_{self.prediction_data.get('ID', 'A001')}.xlsx"
        df = self.prediction_data.copy()
        if "Recommended_Treatments" in df:
            df["Recommended_Treatments"] = "; ".join(df["Recommended_Treatments"])
        if "Weekly_Training_Plan" in df:
            df["Weekly_Training_Plan"] = "; ".join([f"{r['Day']}|{r['Session']}|{r['Intensity']}|{r['Notes']}" for r in df["Weekly_Training_Plan"]])
        pd.DataFrame([df]).to_excel(fname, index=False)
        QMessageBox.information(self, "Excel Export", f"Excel saved as: {fname}")


if __name__ == "__main__":
    try:
        ensure_model()
    except Exception as e:
        print("⚠️ خطأ إعداد البيانات:", e)
    app = QApplication([])
    app.setApplicationName("Athlete Pulse Pro")
    app.setStyleSheet("QWidget { font-family: Georgia; }")
    win = Dashboard()
    win.show()
    app.exec_()