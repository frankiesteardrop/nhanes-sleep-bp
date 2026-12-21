"""Render the Persian Phase 1 report (HTML) and print it to PDF with headless Chrome.

Every number in the report is injected from the analysis results, so the text
can never drift from the tables. Student details come from project_meta.json.
"""
import json
import math
import os
import re
import platform
import shutil
import subprocess
from pathlib import Path

import jinja2

from . import config

FA_DIGITS = str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹")


def fa(x, d=1):
    """Format a number with Persian digits, '٬' thousands and '٫' decimal separators."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "—"
    s = f"{x:,.{d}f}"
    neg = s.startswith("-") and float(s) != 0       # no "−0.000"
    s = s.lstrip("-").replace(",", "٬").replace(".", "٫").translate(FA_DIGITS)
    # isolate signed numbers left-to-right so the sign stays in front of the digits in RTL text
    return f"\u2066−{s}\u2069" if neg else s


def fai(x):
    return fa(x, 0)


def signed(x, d=1):
    return f"\u2066+{fa(x, d)}\u2069" if float(f"{x:.{d}f}") > 0 else fa(x, d)


def fanum(text):
    """Persian digits for a free-text label such as '20-39' or '<1.30'."""
    return str(text).replace(".", "٫").translate(FA_DIGITS)


# --------------------------------------------------------------------------
# Persian labels (data values stay in English in the code and CSV files)
# --------------------------------------------------------------------------
LEVELS = {
    "Men": "مرد", "Women": "زن", "Yes": "بله", "No": "خیر", "Missing": "گمشده",
    "20-39": "۲۰ تا ۳۹", "40-59": "۴۰ تا ۵۹", "60+": "۶۰ و بیشتر",
    "Mexican American": "مکزیکی‌تبار", "Other Hispanic": "سایر اسپانیایی‌تبارها",
    "Non-Hispanic White": "سفیدپوست غیراسپانیایی", "Non-Hispanic Black": "سیاه‌پوست غیراسپانیایی",
    "Non-Hispanic Asian": "آسیایی‌تبار غیراسپانیایی", "Other/Multiracial": "سایر نژادها / چندنژادی",
    "Less than 9th grade": "کمتر از پایهٔ نهم", "9-11th grade": "پایهٔ ۹ تا ۱۱ (بدون دیپلم)",
    "High school/GED": "دیپلم یا معادل آن", "Some college/AA": "دانشگاهی ناتمام / کاردانی",
    "College graduate+": "کارشناسی و بالاتر",
    "<1.30": "کمتر از ۱٫۳ (کم‌درآمد)", "1.30-3.49": "۱٫۳ تا ۳٫۴۹", ">=3.50": "۳٫۵ و بیشتر",
    "Never": "هرگز سیگار نکشیده", "Former": "سیگاری سابق", "Current": "سیگاری فعلی",
    "Underweight (<18.5)": "کم‌وزن (کمتر از ۱۸٫۵)", "Normal (18.5-24.9)": "طبیعی (۱۸٫۵ تا ۲۴٫۹)",
    "Overweight (25-29.9)": "اضافه‌وزن (۲۵ تا ۲۹٫۹)", "Obesity (>=30)": "چاقی (۳۰ و بیشتر)",
    "Short (<7 h)": "کوتاه (کمتر از ۷ ساعت)", "Recommended (7 to <9 h)": "توصیه‌شده (۷ تا کمتر از ۹ ساعت)",
    "Long (>=9 h)": "طولانی (۹ ساعت و بیشتر)",
    "Normal": "طبیعی (<۱۲۰ و <۸۰)", "Elevated": "بالا (۱۲۰ تا ۱۲۹ و <۸۰)",
    "Stage 1": "مرحلهٔ ۱ (۱۳۰ تا ۱۳۹ یا ۸۰ تا ۸۹)", "Stage 2": "مرحلهٔ ۲ (≥۱۴۰ یا ≥۹۰)",
}
CAT_VARS = {
    "sex": "جنس", "age_group": "گروه سنی (سال)", "race": "نژاد و تبار اسپانیایی",
    "education": "تحصیلات", "pir_cat": "نسبت درآمد خانوار به خط فقر", "smoking": "وضعیت مصرف سیگار",
    "bmi_cat": "طبقهٔ نمایهٔ تودهٔ بدنی (kg/m²)", "sleep_cat": "طبقهٔ خواب معمول",
    "bp_cat": "طبقهٔ فشار خون اندازه‌گیری‌شده (mmHg)", "bp_med": "مصرف داروی کاهندهٔ فشار خون",
    "htn": "پرفشاری خون (تعریف ACC/AHA ۲۰۱۷)",
}
QUANT_VARS = {
    "sbp": "فشار خون سیستولی", "dbp": "فشار خون دیاستولی", "sleep_avg": "خواب معمول (میانگین هفتگی)",
    "sleep_wd": "خواب روزهای کاری", "sleep_we": "خواب آخر هفته", "age": "سن",
    "bmi": "نمایهٔ تودهٔ بدنی", "waist": "دور کمر", "pir": "نسبت درآمد به خط فقر",
}
UNITS = {"mmHg": "mmHg", "h/day": "ساعت در روز", "years": "سال", "kg/m2": "kg/m²", "cm": "cm", "ratio": "نسبت"}
RVW = {
    "Mean systolic BP (mmHg)": "میانگین فشار سیستولی (mmHg)",
    "Mean diastolic BP (mmHg)": "میانگین فشار دیاستولی (mmHg)",
    "Mean habitual sleep (h/day)": "میانگین خواب معمول (ساعت در روز)",
    "Mean age (years)": "میانگین سن (سال)", "Mean BMI (kg/m2)": "میانگین BMI (kg/m²)",
    "Hypertension (%)": "درصد پرفشاری خون", "Taking BP medication (%)": "درصد مصرف داروی فشار خون",
    "Short sleep < 7 h (%)": "درصد خواب کوتاه (<۷ ساعت)", "Long sleep >= 9 h (%)": "درصد خواب طولانی (≥۹ ساعت)",
    "Obesity, BMI >= 30 (%)": "درصد چاقی (BMI ≥ ۳۰)", "Aged 60+ (%)": "درصد افراد ۶۰ سال و بیشتر",
    "Women (%)": "درصد زنان", "Non-Hispanic White (%)": "درصد سفیدپوست غیراسپانیایی",
}
FLOW = [
    "همهٔ شرکت‌کنندگان فایل DEMO_L", "سن ۲۰ سال یا بیشتر", "معاینه‌شده در MEC (RIDSTATR = 2)",
    "باردار نبودن هنگام معاینه (RIDEXPRG ≠ 1)", "دست‌کم یک خوانش معتبر سیستولی و دیاستولی",
    "گزارش ساعت خواب روزهای کاری و آخر هفته", "معلوم‌بودن وضعیت مصرف داروی فشار خون",
]
FLOW_WHY = [
    "نقطهٔ شروع: همهٔ افراد نمونه",
    "جمعیت هدف بزرگسالان است؛ متغیر تحصیلات نیز فقط برای ۲۰+ منتشر می‌شود",
    "فشار خون فقط در مرکز معاینهٔ سیار (MEC) اندازه‌گیری می‌شود",
    "بارداری فشار خون را به‌طور فیزیولوژیک تغییر می‌دهد (همانند روش NCHS)",
    "پاسخ اصلی بدون اندازه‌گیری تعریف‌پذیر نیست",
    "متغیر توضیحی اصلی (میانگین هفتگی) به هر دو مقدار نیاز دارد",
    "بخشی از تعریف پرفشاری خون است",
]
FILES_FA = {
    "DEMO_L": "جمعیت‌شناختی، وضعیت مصاحبه/معاینه، وزن‌ها و متغیرهای طرح",
    "BPXO_L": "سه خوانش فشار خون با دستگاه نوسان‌سنجی (Omron HEM-907XL)",
    "BMX_L": "اندازه‌گیری‌های بدنی: وزن، قد، BMI، دور کمر",
    "SLQ_L": "ساعت معمول به خواب رفتن و بیدار شدن و ساعات خواب مشتق‌شده",
    "BPQ_L": "سابقهٔ تشخیص پرفشاری و مصرف دارو",
    "SMQ_L": "مصرف سیگار",
}
COMPONENT_FA = {"Demographics": "جمعیت‌شناختی", "Examination (MEC)": "معاینه (MEC)",
                "Questionnaire (home/phone)": "پرسش‌نامه (منزل/تلفن)"}
ELIG_FA = {"all ages": "همهٔ سنین", "8+ years": "۸ سال و بیشتر", "16+ years": "۱۶ سال و بیشتر",
           "18+ years": "۱۸ سال و بیشتر"}
QUALITY_FA = [
    ("رکورد تکراری (یک SEQN دو بار در یک فایل)", "یافت نشد؛ هر سطر = یک نفر"),
    ("کد «امتناع / نمی‌دانم» (۷ و ۹)", "به گمشده تبدیل شد"),
    ("کد «امتناع / نمی‌دانم» (۷ و ۹)", "به گمشده تبدیل شد"),
    ("خالی‌بودن BPQ150 به‌دلیل الگوی پرش (BPQ020 = خیر)", "«عدم مصرف دارو» کدگذاری شد، نه گمشده"),
    ("نقض الگوی پرش: پاسخ BPQ150 با BPQ020 ≠ بله", "یافت نشد"),
    ("کد «امتناع / نمی‌دانم»", "به گمشده تبدیل شد"),
    ("کد «امتناع / نمی‌دانم»", "به گمشده تبدیل شد"),
    ("ساعت خواب/بیداری با کد ۷۷۷۷۷ یا ۹۹۹۹۹", "ساعات خواب گمشده؛ در گام ۶ جریان حذف"),
    ("کدگذاری سقف پایین (۲ = «کمتر از ۳ ساعت»)", "به‌صورت ۲ نگه داشته شد؛ طبقهٔ «کوتاه» تغییری نمی‌کند"),
    ("کدگذاری سقف بالا (۱۴ = «۱۴ ساعت یا بیشتر»)", "به‌صورت ۱۴ نگه داشته شد؛ طبقهٔ «طولانی» تغییری نمی‌کند"),
    ("ناسازگاری SLD012 با ساعت خواب/بیداری بازمحاسبه‌شده", "صفر: روش مشتق‌سازی NCHS دقیقاً بازتولید شد"),
    ("سن با سقف ۸۰ (۸۰ = ۸۰ سال یا بیشتر)", "نگه داشته شد؛ میانگین سن اندکی کم‌برآورد؛ استفاده از گروه سنی"),
    ("نسبت درآمد به فقر گمشده", "نگه داشته شد (فقط هم‌متغیر)؛ طبقهٔ جداگانه"),
    ("نسبت درآمد به فقر با سقف ۵", "نگه داشته شد"),
    ("فقط یک یا دو خوانش از سه خوانش فشار", "میانگین خوانش‌های موجود (قاعدهٔ NCHS)"),
    ("سیستولی ≤ دیاستولی در یک خوانش", "یافت نشد (قاعدهٔ ویرایش دستگاه)"),
    ("اختلاف بیش از ۳۰ mmHg بین خوانش‌های سیستولی یک فرد", "علامت‌گذاری و حفظ شد (نوسان محتمل)"),
    ("BMI کمتر از ۱۵ یا بیشتر از ۷۰", "علامت‌گذاری و حفظ شد (اندازه‌گیری توسط کارشناس)"),
    ("کد بارداری برای مردان", "یافت نشد"),
]
VALID_FA = {
    "Hypertension, adults 18+ (%)": "پرفشاری خون، بزرگسالان ۱۸+",
    "Hypertension, men 18+ (%)": "پرفشاری خون، مردان ۱۸+",
    "Hypertension, women 18+ (%)": "پرفشاری خون، زنان ۱۸+",
    "Hypertension, ages 18-39 (%)": "پرفشاری خون، ۱۸ تا ۳۹ سال",
    "Hypertension, ages 40-59 (%)": "پرفشاری خون، ۴۰ تا ۵۹ سال",
    "Hypertension, ages 60+ (%)": "پرفشاری خون، ۶۰ سال و بیشتر",
    "Obesity, adults 20+ (%)": "چاقی، بزرگسالان ۲۰+",
    "Severe obesity, adults 20+ (%)": "چاقی شدید (BMI ≥ ۴۰)، بزرگسالان ۲۰+",
}
MISS_FA = {
    "Income-to-poverty ratio": "نسبت درآمد به فقر", "Waist circumference": "دور کمر",
    "Systolic BP": "فشار سیستولی", "Diastolic BP": "فشار دیاستولی", "BMI": "BMI",
    "Sleep, weekends": "خواب آخر هفته", "Sleep, weekdays": "خواب روزهای کاری",
    "BP medication status": "وضعیت داروی فشار", "Smoking status": "مصرف سیگار", "Education": "تحصیلات",
}


def _meta():
    p = config.ROOT / "project_meta.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def _key_numbers(t):
    """Values quoted in the prose, gathered in one place."""
    rvw = t["rvw"].set_index("statistic")
    q = t["quant"].set_index("var")
    cmp = t["cmp"]
    allc = cmp[cmp["age_stratum"] == "All ages"].set_index("sleep_cat")
    S, R, L = config.SLEEP_LABELS
    rr = t["rr"].set_index("age")
    freq = t["freq"]

    def fw(var, level):
        r = freq[(freq["var"] == var) & (freq["level"] == level)].iloc[0]
        return r

    k = {
        "rvw": rvw, "q": q, "allc": allc, "S": S, "R": R, "L": L,
        "flow": t["flow"]["n_remaining"].tolist(), "excl": t["flow"]["n_excluded"].tolist(),
        "rr_all": rr.loc["All Ages"], "rr": rr,
        "valid": t["valid"].set_index("estimate"),
        "max_valid_diff": t["valid"]["difference"].abs().max(),
        "short_vs_rec_sbp_w": allc.loc[S, "sbp_mean_w"] - allc.loc[R, "sbp_mean_w"],
        "long_vs_rec_sbp_w": allc.loc[L, "sbp_mean_w"] - allc.loc[R, "sbp_mean_w"],
        "sbp_sd": q.loc["sbp", "sd"],
        "htn_yes": fw("htn", "Yes"), "med_yes": fw("bp_med", "Yes"),
        "quality": t["quality"].reset_index(drop=True),
        "wage": t["wage"].set_index("age_group"),
        "cmp_med": t["cmp_med"],
        **t["extra"],
    }
    k["d_short"] = k["short_vs_rec_sbp_w"] / k["sbp_sd"]
    k["d_long"] = k["long_vs_rec_sbp_w"] / k["sbp_sd"]
    a = t["cmp"].set_index(["age_stratum", "sleep_cat"])
    k["cmp_idx"] = a
    return k


def _env(phase_dir):
    """Jinja environment: the phase's own template folder plus the shared assets (CSS)."""
    env = jinja2.Environment(loader=jinja2.FileSystemLoader([phase_dir / "template", config.ASSET_DIR]),
                             autoescape=False, trim_blocks=True, lstrip_blocks=True)
    env.filters.update(fa=fa, fai=fai, signed=signed, fanum=fanum,
                       lv=lambda s: LEVELS.get(str(s), fanum(s)))
    return env


def render(t):
    if len(QUALITY_FA) != len(t["quality"]):
        raise ValueError("QUALITY_FA must match the rows of the quality table")
    env = _env(config.PHASE1_DIR)
    html = env.get_template("phase1.html.j2").render(
        t=t, k=_key_numbers(t), meta=_meta(), cfg=config,
        CAT_VARS=CAT_VARS, QUANT_VARS=QUANT_VARS, UNITS=UNITS, RVW=RVW, FLOW=FLOW, FLOW_WHY=FLOW_WHY,
        FILES_FA=FILES_FA, COMPONENT_FA=COMPONENT_FA, ELIG_FA=ELIG_FA, QUALITY_FA=QUALITY_FA,
        VALID_FA=VALID_FA, MISS_FA=MISS_FA, LEVELS=LEVELS,
    )
    out = config.PHASE1_DIR / "phase1.html"
    out.write_text(html, encoding="utf-8")
    return out


def _find_chrome():
    candidates = {
        "Darwin": ["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
                   "/Applications/Chromium.app/Contents/MacOS/Chromium",
                   "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge"],
        "Windows": [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
                    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
                    os.path.expandvars(r"%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe"),
                    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
                    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"],
    }.get(platform.system(), [])
    for c in candidates:
        if Path(c).exists():
            return c
    for name in ("google-chrome", "chromium", "chromium-browser", "chrome", "msedge"):
        if shutil.which(name):
            return shutil.which(name)
    raise FileNotFoundError("Chrome/Chromium/Edge not found; open reports/phase1/phase1.html "
                            "in a browser and print it to PDF instead.")


def _to_pdf_playwright(html_path, pdf_path):
    """Fallback: print with Playwright's bundled Chromium (pip install playwright)."""
    from playwright.sync_api import sync_playwright
    with sync_playwright() as pw:
        b = pw.chromium.launch()
        page = b.new_page()
        page.goto(html_path.resolve().as_uri())
        page.wait_for_timeout(1500)
        page.pdf(path=str(pdf_path), format="A4", prefer_css_page_size=True, print_background=True)
        b.close()
    return pdf_path


def to_pdf(html_path, pdf_path=config.PDF_PATH):
    try:
        chrome = _find_chrome()
    except FileNotFoundError:
        return _to_pdf_playwright(html_path, pdf_path)
    subprocess.run([chrome, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    "--run-all-compositor-stages-before-draw", "--virtual-time-budget=15000",
                    f"--print-to-pdf={pdf_path}", html_path.resolve().as_uri()],
                   check=True, capture_output=True)
    return pdf_path


# --------------------------------------------------------------------------
# Phase 2
# --------------------------------------------------------------------------
GROUP_FA = {"All adults": "همهٔ بزرگسالان", "Sleep": "خواب", "Sex": "جنس", "Age": "سن", "Age x sex": "سن × جنس"}


def group_fa(label):
    """'Age x sex: 20-39, Men' -> Persian."""
    if ": " not in label:
        return GROUP_FA.get(label, label)
    kind, rest = label.split(": ", 1)
    parts = [LEVELS.get(x, fanum(x)) for x in rest.split(", ")]
    return f"{GROUP_FA[kind]}: " + "، ".join(parts)


def _key_numbers2(o, n_analytic):
    cond = o["cond"].set_index("group")
    k = {
        "n": n_analytic, "cond": cond,
        "S": config.SLEEP_LABELS[0], "R": config.SLEEP_LABELS[1], "L": config.SLEEP_LABELS[2],
        "wvf": o["wvf"].set_index("probability"), "tot": o["total"].set_index("age_group"),
        "ts": o["total_summary"], "binom": o["binom"].set_index("scheme"),
        "bw": o["binom_within"].set_index("age_group"), "normal": o["normal"].set_index("variable"),
        "tails": o["tails"].set_index("threshold"), "ex": o["expect"].reset_index(drop=True),
        "cov": o["cov"].set_index(["x", "y"]), "pp": o["pp"],
        "bayes": o["bayes"].set_index(["sleep_cat", "version"]),
        "indep": o["indep"].set_index(["age_stratum", "sleep_cat"]),
        "joint": o["joint"],
    }
    j = o["joint"]
    k["joint_w"] = {(r.sleep_cat, r.htn): r.p_joint_w for r in j.itertuples()}
    k["joint_u"] = {(r.sleep_cat, r.htn): r.p_joint for r in j.itertuples()}
    k["joint_n"] = {(r.sleep_cat, r.htn): r.n for r in j.itertuples()}
    k["prod_w"] = {(r.sleep_cat, r.htn): r.p_product_w for r in j.itertuples()}
    return k


def render2(o, n_analytic):
    env = _env(config.PHASE2_DIR)
    env.filters.update(gfa=group_fa)
    html = env.get_template("phase2.html.j2").render(
        o=o, k=_key_numbers2(o, n_analytic), meta=_meta(), cfg=config, LEVELS=LEVELS)
    out = config.PHASE2_DIR / "phase2.html"
    out.write_text(html, encoding="utf-8")
    return out


# --------------------------------------------------------------------------
# Phase 3
# --------------------------------------------------------------------------
def pval(p):
    """p-value in Persian digits; very small values as '< 0.001'."""
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return "—"
    return "\u2066&lt; ۰٫۰۰۱\u2069" if p < 0.001 else fa(p, 3)


def ci_fa(lo, hi, d=1, scale=1.0):
    """'[lo، hi]' as one left-to-right unit so the bracket order survives RTL text."""
    return f"\u2066[{fa(lo * scale, d)}، {fa(hi * scale, d)}]\u2069"


def _key_numbers3(o, n_analytic):
    S, R, L = config.SLEEP_LABELS
    cmp = o["cmp"].set_index(["outcome", "g1", "g2"])
    k = {
        "n": n_analytic, "S": S, "R": R, "L": L, "D": o["design"],
        "est": o["est"].set_index(["group", "outcome"]), "cmp": cmp,
        "sim": o["sim"], "sim_attrs": o["sim"].attrs, "an": o["anova"],
        "boot": o["boot"].reset_index(drop=True), "val": o["val"], "naive": o["naive_boot"],
        "sub": o["sub"].set_index(["stratum", "outcome", "g1"]), "pa": o["paired"],
        "wald": o["anova"]["wald"],
    }
    from scipy import stats as _st
    k["ovl"] = float(2 * _st.norm.cdf(-abs(float(cmp.loc[("sbp", S, R), "effect"])) / 2))
    k["tcrit"] = float(_st.t.ppf(0.975, o["design"].df))
    k["val_max_jk"] = float((o["val"]["ratio_jk"] - 1).abs().max())
    k["val_max_boot"] = float((o["val"]["ratio_boot"] - 1).abs().max())
    k["deff_range"] = (float(o["est"]["deff"].min()), float(o["est"]["deff"].max()))
    return k


def render3(o, n_analytic):
    env = _env(config.PHASE3_DIR)
    env.filters.update(pval=pval, ci=ci_fa)
    html = env.get_template("phase3.html.j2").render(
        o=o, k=_key_numbers3(o, n_analytic), meta=_meta(), cfg=config, LEVELS=LEVELS)
    html = re.sub(r"=\s*(\u2066&lt;)", r"\1", html)       # "p = < 0.001" -> "p < 0.001"
    out = config.PHASE3_DIR / "phase3.html"
    out.write_text(html, encoding="utf-8")
    return out
