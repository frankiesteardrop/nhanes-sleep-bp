"""Render the Persian Phase 1 report (HTML) and print it to PDF with headless Chrome.

Every number in the report is injected from the analysis results, so the text
can never drift from the tables. Student details come from project_meta.json.
"""
import json
import math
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
    neg = s.startswith("-")
    s = s.lstrip("-").replace(",", "٬").replace(".", "٫").translate(FA_DIGITS)
    return ("−" + s) if neg else s


def fai(x):
    return fa(x, 0)


def signed(x, d=1):
    return ("+" if x > 0 else "") + fa(x, d)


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


def render(t):
    if len(QUALITY_FA) != len(t["quality"]):
        raise ValueError("QUALITY_FA must match the rows of the quality table")
    env = jinja2.Environment(loader=jinja2.FileSystemLoader(config.PHASE1_DIR / "template"),
                             autoescape=False, trim_blocks=True, lstrip_blocks=True)
    env.filters.update(fa=fa, fai=fai, signed=signed, fanum=fanum,
                       lv=lambda s: LEVELS.get(str(s), fanum(s)))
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
                    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"],
    }.get(platform.system(), [])
    for c in candidates:
        if Path(c).exists():
            return c
    for name in ("google-chrome", "chromium", "chromium-browser", "chrome", "msedge"):
        if shutil.which(name):
            return shutil.which(name)
    raise FileNotFoundError("Chrome/Chromium/Edge not found; open reports/phase1/phase1.html "
                            "in a browser and print it to PDF instead.")


def to_pdf(html_path):
    chrome = _find_chrome()
    subprocess.run([chrome, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    "--run-all-compositor-stages-before-draw", "--virtual-time-budget=15000",
                    f"--print-to-pdf={config.PDF_PATH}", html_path.resolve().as_uri()],
                   check=True, capture_output=True)
    return config.PDF_PATH
