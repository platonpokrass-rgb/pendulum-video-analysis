"""
Лабораторная работа: колебания математического маятника.

Автоматический видеоанализ: трекинг груза, восстановление угла отклонения,
определение периода и затухания, сравнение с теорией и оценка погрешностей.

Что изменено относительно первой версии скрипта:
1. Положение точки подвеса не задаётся вручную, а восстанавливается по самой
   траектории: центр масс груза движется по окружности радиуса l с центром в
   точке подвеса, поэтому координаты центра окружности и есть точка подвеса.
2. Масштаб "пиксели -> метры" берётся из радиуса этой окружности, поскольку он
   равен длине нити l. Отдельная рулетка в кадре не нужна, и исключено
   противоречие между калибровкой и длиной нити.
3. Период считается тремя независимыми способами: по экстремумам с
   параболической интерполяцией, по автокорреляции и по фиту затухающей
   синусоиды. Параболическая интерполяция убирает квантование периода по
   кадрам, которое в первой версии давало разброс ±1 кадр (0.033 с).
4. Добавлена поправка на конечную амплитуду: T = T0 * (1 + theta0^2 / 16).
5. Файл данных содержит те же столбцы, которые пишет скрипт, поэтому таблица
   и код всегда согласованы.

Запуск:
    python kod_v2.py                 # обработка видео из VIDEO_PATH
    python kod_v2.py --from-csv pendulum_data.csv   # только расчёт по готовой таблице

Зависимости: numpy, opencv-python, matplotlib.
"""

import sys
import csv
import numpy as np
import matplotlib.pyplot as plt

# =============================================================================
# 1. БЛОК ВХОДНЫХ ПАРАМЕТРОВ
# =============================================================================
VIDEO_PATH = "video_2026-12-29_20-24-22.mp4"

L_METERS = 0.385          # длина нити от точки подвеса до центра груза, м
DELTA_L = 0.002           # погрешность измерения длины, м
G_ACCEL = 9.8155          # табличное ускорение свободного падения для Москвы, м/с^2
DELTA_G = 0.005           # погрешность табличного g

FPS_FALLBACK = 30.0       # запасное значение fps, если контейнер его не отдал
TIME_START = None         # с: None = вся запись; здесь колебания свободны с нулевой секунды
TIME_END = None           # с: None = до конца записи

# Сегментация груза по цвету в HSV: тёмный матовый шарик
HSV_LOWER = np.array([0, 0, 0], dtype=np.uint8)
HSV_UPPER = np.array([180, 255, 65], dtype=np.uint8)
MIN_CONTOUR_AREA = 100.0  # px^2: отсекаем мелкие блики и шум
MAX_CONTOUR_AREA = 8000.0 # px^2: отсекаем крупные тёмные области (тень, фон)

OUTPUT_CSV = "pendulum_data.csv"
OUTPUT_PNG = "grafiki.png"


# =============================================================================
# 2. ТРЕКИНГ ГРУЗА ПО ВИДЕО
# =============================================================================
def track_object(video_path):
    """Покадрово находит центр масс груза. Возвращает t, x, y (пиксели) и fps."""
    import cv2  # импорт внутри функции: расчёт по готовой таблице работает без OpenCV

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Не удалось открыть видеофайл: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or np.isnan(fps):
        fps = FPS_FALLBACK

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    xs, ys = [], []
    frame_idx = 0
    lost = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, HSV_LOWER, HSV_UPPER)
        # открытие убирает одиночные пиксели, закрытие заливает дырки внутри груза
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        best, best_area = None, 0.0
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if MIN_CONTOUR_AREA <= area <= MAX_CONTOUR_AREA and area > best_area:
                m = cv2.moments(cnt)
                if m["m00"] != 0:
                    best = (m["m10"] / m["m00"], m["m01"] / m["m00"])
                    best_area = area

        if best is None:
            xs.append(np.nan)   # кадр потерян: честно помечаем, а не выбрасываем
            ys.append(np.nan)
            lost += 1
        else:
            xs.append(best[0])
            ys.append(best[1])

        frame_idx += 1

    cap.release()

    if frame_idx == 0:
        raise ValueError("Видеофайл пуст или не читается.")

    print(f"Кадров всего: {frame_idx}, потеряно при трекинге: {lost} "
          f"({100.0 * lost / frame_idx:.2f}%)")

    t = np.arange(frame_idx, dtype=float) / fps
    return t, np.array(xs), np.array(ys), fps


# =============================================================================
# 3. ЗАПОЛНЕНИЕ ПРОПУСКОВ
# =============================================================================
def fill_gaps(t, signal):
    """Линейная интерполяция по времени вместо потерянных кадров (NaN)."""
    good = ~np.isnan(signal)
    if good.sum() < 2:
        raise ValueError("Слишком мало распознанных кадров: трекинг не удался.")
    out = signal.copy()
    out[~good] = np.interp(t[~good], t[good], signal[good])
    return out


# =============================================================================
# 4. ТОЧКА ПОДВЕСА И МАСШТАБ: АППРОКСИМАЦИЯ ТРАЕКТОРИИ ОКРУЖНОСТЬЮ
# =============================================================================
def fit_circle(x, y, iters=200):
    """
    Аппроксимирует траекторию центра масс окружностью и возвращает её центр,
    радиус и СКО радиальной невязки.

    Начальное приближение берётся из алгебраического решения
    x^2 + y^2 + D*x + E*y + F = 0, затем уточняется методом Гаусса-Ньютона
    по геометрической невязке (расстояние до центра минус радиус).
    """
    n = len(x)
    A = np.array([[x @ x, x @ y, x.sum()],
                  [x @ y, y @ y, y.sum()],
                  [x.sum(), y.sum(), float(n)]])
    rhs = np.array([-(x @ (x * x + y * y)), -(y @ (x * x + y * y)), -(x * x + y * y).sum()])
    D, E, F = np.linalg.solve(A, rhs)
    cx, cy = -D / 2.0, -E / 2.0
    R = np.sqrt(max(cx * cx + cy * cy - F, 1e-9))

    for _ in range(iters):
        dx = x - cx
        dy = y - cy
        d = np.hypot(dx, dy)
        d[d == 0] = 1e-12
        r = d - R
        J = np.column_stack([-dx / d, -dy / d, -np.ones(n)])
        JtJ = J.T @ J
        Jtr = J.T @ r
        step = np.linalg.solve(JtJ, -Jtr)
        cx += step[0]
        cy += step[1]
        R += step[2]
        if np.max(np.abs(step)) < 1e-10:
            break

    rms = float(np.sqrt(np.mean((np.hypot(x - cx, y - cy) - R) ** 2)))
    return cx, cy, R, rms


def angle_from_pivot(x, y, cx, cy):
    """Угол отклонения нити от вертикали: 0 -- груз внизу, знак по оси X."""
    return np.arctan2(x - cx, y - cy)


# =============================================================================
# 5. ПЕРИОД И ЗАТУХАНИЕ
# =============================================================================
def find_extrema(t, signal):
    """
    Ищет локальные экстремумы и уточняет их положение параболой по трём точкам.
    Без этого шага период квантуется по кадрам: при 30 fps соседние периоды
    выходят 38 и 37 кадров, то есть 1.2667 и 1.2333 с.
    """
    peaks = []
    for i in range(1, len(signal) - 1):
        a, b, c = signal[i - 1], signal[i], signal[i + 1]
        if b > a and b >= c:          # локальный максимум
            den = a - 2 * b + c
            off = (a - c) / (2 * den) if den != 0 else 0.0
            amp = b - 0.25 * (a - c) * off
            peaks.append((t[i] + off * (t[i + 1] - t[i]), amp))
        if b < a and b <= c:          # локальный минимум
            den = a - 2 * b + c
            off = (a - c) / (2 * den) if den != 0 else 0.0
            amp = b - 0.25 * (a - c) * off
            peaks.append((t[i] + off * (t[i + 1] - t[i]), amp))
    return np.array(peaks) if peaks else np.zeros((0, 2))


def period_from_extrema(t, signal):
    """Период как среднее расстояние между соседними одноимёнными экстремумами."""
    ext = find_extrema(t, signal)
    if len(ext) < 4:
        raise ValueError("Слишком мало экстремумов: проверьте окно TIME_START/TIME_END.")
    ext = ext[np.argsort(ext[:, 0])]
    pos = ext[ext[:, 1] > 0]
    tt = pos[:, 0]
    periods = np.diff(tt)
    mean = float(periods.mean())
    sd = float(periods.std(ddof=1)) if len(periods) > 1 else 0.0
    sem = sd / np.sqrt(len(periods)) if len(periods) > 1 else 0.0
    return mean, sd, sem, periods


def _fit_at(t, signal, beta, omega):
    """МНК-подгонка C, S при фиксированных beta и omega. Модель линейна по C, S."""
    e = np.exp(-beta * t)
    c = e * np.cos(omega * t)
    s = e * np.sin(omega * t)
    A = np.array([[c @ c, c @ s], [c @ s, s @ s]])
    rhs = np.array([signal @ c, signal @ s])
    C, S = np.linalg.solve(A, rhs)
    rss = float(np.sum((signal - (C * c + S * s)) ** 2))
    return C, S, rss


def fit_damped_sine(t, signal):
    """
    Подгонка theta(t) = exp(-beta*t) * (C*cos(omega*t) + S*sin(omega*t)).
    Поиск по сетке beta и omega с последовательным сужением: устойчивее
    и понятнее, чем нелинейный curve_fit со случайным начальным приближением.
    Возвращает beta, omega, амплитуду, фазу и СКО невязки.
    """
    best = None
    betas = np.linspace(0.0, 0.010, 11)
    omegas = np.linspace(2 * np.pi / 1.32, 2 * np.pi / 1.18, 81)
    for beta in betas:
        for omega in omegas:
            C, S, rss = _fit_at(t, signal, beta, omega)
            if best is None or rss < best[4]:
                best = (beta, omega, C, S, rss)

    for _ in range(6):  # шесть уточнений вокруг текущего минимума
        b0, w0 = best[0], best[1]
        best = None
        for beta in np.linspace(b0 - 8e-4, b0 + 8e-4, 11):
            for omega in np.linspace(w0 * (1 - 8e-4), w0 * (1 + 8e-4), 41):
                C, S, rss = _fit_at(t, signal, beta, omega)
                if best is None or rss < best[4]:
                    best = (beta, omega, C, S, rss)

    beta, omega, C, S, rss = best
    amp = float(np.hypot(C, S))
    phi = float(np.arctan2(-S, C))
    rms = float(np.sqrt(rss / len(t)))
    return beta, omega, amp, phi, C, S, rms


def period_from_autocorr(t, signal):
    """Независимая проверка периода: первый максимум автокорреляции после нуля."""
    y = signal - signal.mean()
    ac = np.correlate(y, y, mode="full")[len(y) - 1:]
    if ac[0] == 0:
        return np.nan
    ac = ac / ac[0]
    dt = float(np.median(np.diff(t)))
    min_lag = int(0.6 / dt)  # периоды короче 0.6 с не ищем
    for i in range(min_lag + 1, len(ac) - 1):
        if ac[i] > ac[i - 1] and ac[i] >= ac[i + 1]:
            # та же параболическая интерполяция, иначе период квантуется по кадрам
            den = ac[i - 1] - 2 * ac[i] + ac[i + 1]
            off = (ac[i - 1] - ac[i + 1]) / (2 * den) if den != 0 else 0.0
            return float((i + off) * dt)
    return np.nan


def beta_from_envelope(ext):
    """Коэффициент затухания по спаду амплитуд экстремумов: ln|A| линейно по t."""
    tt = ext[:, 0]
    aa = np.abs(ext[:, 1])
    good = aa > 0
    slope, _ = np.polyfit(tt[good], np.log(aa[good]), 1)
    return float(-slope)


# =============================================================================
# 6. ГЛАВНЫЙ БЛОК
# =============================================================================
def main():
    from_csv = "--from-csv" in sys.argv

    if from_csv:
        path = sys.argv[sys.argv.index("--from-csv") + 1]
        with open(path, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        t = np.array([float(r["time_s"]) for r in rows])
        x = np.array([float(r["x_px"]) for r in rows])
        y = np.array([float(r["y_px"]) for r in rows])
        fps = 1.0 / float(np.median(np.diff(t)))
        print(f"Данные загружены из {path}: {len(t)} точек, fps ~ {fps:.2f}")
    else:
        t, x, y, fps = track_object(VIDEO_PATH)
        x = fill_gaps(t, x)
        y = fill_gaps(t, y)

    # окно свободных колебаний
    keep = np.ones_like(t, dtype=bool)
    if TIME_START is not None:
        keep &= t >= TIME_START
    if TIME_END is not None:
        keep &= t <= TIME_END
    t0 = TIME_START if TIME_START is not None else 0.0
    t = t[keep] - t0
    x = x[keep]
    y = y[keep]

    # 1. точка подвеса и масштаб по траектории
    cx, cy, R, rms_circle = fit_circle(x, y)
    px_per_m = R / L_METERS
    print("\n--- ГЕОМЕТРИЯ ---")
    print(f"Центр траектории (точка подвеса): ({cx:.1f}; {cy:.1f}) px")
    print(f"Радиус траектории: {R:.1f} px, СКО радиальной невязки: {rms_circle:.2f} px")
    print(f"Масштаб: {px_per_m:.1f} px/м, 1 px = {1000.0 / px_per_m:.3f} мм")

    # 2. угол отклонения
    theta = angle_from_pivot(x, y, cx, cy)

    # 3. период тремя способами
    T_peaks, sd_one, sem, periods = period_from_extrema(t, theta)
    T_ac = period_from_autocorr(t, theta)
    beta_fit, omega_fit, amp, phi, C, S, rms_fit = fit_damped_sine(t, theta)
    T_fit = 2 * np.pi / omega_fit
    model = np.exp(-beta_fit * t) * (C * np.cos(omega_fit * t) + S * np.sin(omega_fit * t))

    ext = find_extrema(t, theta)
    ext = ext[np.argsort(ext[:, 0])]
    beta_env = beta_from_envelope(ext)

    # 4. теория: малые углы и поправка на конечную амплитуду
    T0 = 2 * np.pi * np.sqrt(L_METERS / G_ACCEL)
    dT0 = T0 * 0.5 * DELTA_L / L_METERS
    T_corr = T0 * (1 + amp ** 2 / 16)
    l_eff = T_fit ** 2 * G_ACCEL / (4 * np.pi ** 2)

    print("\n--- РЕЗУЛЬТАТЫ ---")
    print(f"Амплитуда (фит):                     {np.degrees(amp):.2f} град")
    print(f"Период по экстремумам:               {T_peaks:.4f} +/- {sem:.4f} с "
          f"(СКО одного периода {sd_one:.4f} с, n = {len(periods)})")
    print(f"Период по автокорреляции:            {T_ac:.4f} с")
    print(f"Период по фиту:                      {T_fit:.4f} с")
    print(f"Коэффициент затухания (фит):         {beta_fit:.5f} 1/с")
    print(f"Коэффициент затухания (огибающая):   {beta_env:.5f} 1/с")
    print(f"Логарифмический декремент:           {beta_fit * T_fit:.5f}")
    print(f"СКО невязки фита:                    {np.degrees(rms_fit):.3f} град")
    print("\n--- СРАВНЕНИЕ С ТЕОРИЕЙ ---")
    print(f"T теория (малые углы):               {T0:.4f} +/- {dT0:.4f} с")
    print(f"T теория (с поправкой на амплитуду): {T_corr:.4f} с")
    print(f"Расхождение с малыми углами:         {100 * (T_fit - T0) / T0:+.2f} %")
    print(f"Расхождение с поправкой:             {100 * (T_fit - T_corr) / T_corr:+.2f} %")
    print(f"Длина нити, восстановленная из T:    {l_eff:.4f} м (измерена {L_METERS:.3f} м)")

    # 5. таблица данных: те же столбцы, что читает режим --from-csv
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["time_s", "x_px", "y_px", "theta_rad", "theta_deg", "theta_fit_deg"])
        for i in range(len(t)):
            w.writerow([f"{t[i]:.4f}", f"{x[i]:.2f}", f"{y[i]:.2f}",
                        f"{theta[i]:.6f}", f"{np.degrees(theta[i]):.4f}",
                        f"{np.degrees(model[i]):.4f}"])
    print(f"\nТаблица данных: {OUTPUT_CSV}")

    # 6. графики
    fig = plt.figure(figsize=(13, 15))

    ax1 = fig.add_subplot(3, 1, 1)
    ax1.plot(x, y, lw=1.0, color="navy", label="траектория центра масс")
    ax1.set_title("а) Траектория центра масс груза")
    ax1.set_xlabel("x, пиксели")
    ax1.set_ylabel("y, пиксели")
    ax1.invert_yaxis()
    ax1.grid(alpha=0.4)
    ax1.legend()

    ax2 = fig.add_subplot(3, 1, 2)
    ax2.plot(t, np.degrees(theta), lw=1.0, color="navy", label="θ(t), эксперимент")
    ax2.plot(t, np.degrees(model), lw=1.3, color="crimson",
             label="модель: A·exp(−βt)·cos(ωt+φ)")
    ax2.plot(ext[:, 0], np.degrees(ext[:, 1]), "o", ms=4, color="green", label="экстремумы")
    ax2.set_title("б) Угол отклонения θ(t) и модель затухающих колебаний")
    ax2.set_xlabel("время t, с")
    ax2.set_ylabel("θ, градусы")
    ax2.grid(alpha=0.4)
    ax2.legend()

    ax3 = fig.add_subplot(3, 1, 3)
    ax3.plot(t, np.degrees(theta - model), lw=1.0, color="purple")
    ax3.axhline(0, color="black", ls="--", lw=1)
    ax3.set_title("в) Невязка модели Δθ = θ эксп. − θ модель")
    ax3.set_xlabel("время t, с")
    ax3.set_ylabel("Δθ, градусы")
    ax3.grid(alpha=0.4)

    fig.tight_layout()
    fig.savefig(OUTPUT_PNG, dpi=150)
    print(f"Графики: {OUTPUT_PNG}")


if __name__ == "__main__":
    main()
