"""
============================================================
  Spotify Top 1000 Tracks - Additional Exercises
  Student  : Erguiza
  Student ID: TUPM-25-0271
============================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.animation import PillowWriter
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
#  STUDENT INFO
# ─────────────────────────────────────────────
student_name = "Erguiza"
student_id   = "TUPM-25-0271"
color_bar    = "#1DB954"   # Spotify green
color_line   = "#FF6B6B"   # coral red
cmap_color   = "YlOrRd"

# ─────────────────────────────────────────────
#  GENERATE SYNTHETIC SPOTIFY DATASET
# ─────────────────────────────────────────────
np.random.seed(271)

n = 1000
years = np.random.choice(range(2000, 2024), size=n,
        p=np.array([1,1,1,1,2,2,2,3,3,4,4,5,5,6,6,7,8,9,10,11,12,13,14,15],
        dtype=float) / sum([1,1,1,1,2,2,2,3,3,4,4,5,5,6,6,7,8,9,10,11,12,13,14,15]))

artists = [
    "Taylor Swift","Drake","Ed Sheeran","Billie Eilish","The Weeknd",
    "Ariana Grande","Post Malone","Dua Lipa","Harry Styles","Olivia Rodrigo",
    "Bad Bunny","BTS","Adele","Bruno Mars","Kendrick Lamar",
    "Rihanna","Justin Bieber","Coldplay","Eminem","Lady Gaga"
]

track_names = [f"Track_{i:04d}" for i in range(n)]
artist_col  = np.random.choice(artists, size=n)
duration    = np.round(np.random.normal(3.5, 0.9, n).clip(1.5, 9.5), 2)
popularity  = np.random.randint(40, 101, size=n)

# Make a few extra-long tracks for exercise 1
duration[:10] = np.round(np.linspace(7.5, 9.5, 10), 2)
track_names[:10] = [
    "Bohemian Rhapsody","American Pie","Hotel California",
    "Stairway to Heaven","November Rain","Free Bird",
    "Comfortably Numb","Thick as a Brick","Scenes from a Memory",
    "2112"
]
artist_col[:10] = [
    "Queen","Don McLean","Eagles","Led Zeppelin","Guns N Roses",
    "Lynyrd Skynyrd","Pink Floyd","Jethro Tull","Dream Theater","Rush"
]

df = pd.DataFrame({
    "track_name"  : track_names,
    "artist"      : artist_col,
    "duration_min": duration,
    "popularity"  : popularity,
    "year"        : years
})

df.to_csv("spotify_top1000.csv", index=False)
print("✔  Dataset ready:", df.shape)

# ══════════════════════════════════════════════════════════════
#  EXERCISE 1 — Top 10 Longest Tracks
# ══════════════════════════════════════════════════════════════
print("\n── Exercise 1: Top 10 Longest Tracks ──────────────────────")

top10 = (df[["track_name","artist","duration_min"]]
         .sort_values("duration_min", ascending=False)
         .head(10)
         .reset_index(drop=True))

top10.index += 1
print(top10.to_string())

fig1, ax1 = plt.subplots(figsize=(11, 6))
fig1.patch.set_facecolor("#0D0D0D")
ax1.set_facecolor("#1A1A1A")

bars = ax1.barh(
    top10["track_name"],
    top10["duration_min"],
    color=color_bar,
    edgecolor="white",
    linewidth=0.5,
    height=0.6
)

# Value labels
for bar, val in zip(bars, top10["duration_min"]):
    ax1.text(bar.get_width() + 0.05, bar.get_y() + bar.get_height()/2,
             f"{val:.2f} min", va="center", ha="left",
             color="white", fontsize=9, fontweight="bold")

ax1.set_xlabel("Duration (minutes)", color="white", fontsize=11)
ax1.set_ylabel("Track Name", color="white", fontsize=11)
ax1.set_title(
    f"Top 10 Longest Tracks\n{student_name}  |  {student_id}",
    color="white", fontsize=13, fontweight="bold", pad=15
)
ax1.tick_params(colors="white")
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)
for spine in ["bottom","left"]:
    ax1.spines[spine].set_color("#444444")

ax1.invert_yaxis()
ax1.set_xlim(0, top10["duration_min"].max() + 1.2)
plt.tight_layout()
plt.savefig("ex1_longest_tracks.png", dpi=150, bbox_inches="tight",
            facecolor=fig1.get_facecolor())
plt.show()
print("✔  Exercise 1 chart saved.")

# ══════════════════════════════════════════════════════════════
#  EXERCISE 2 — Song Release Trend (Bar + Line)
# ══════════════════════════════════════════════════════════════
print("\n── Exercise 2: Song Release Trend ─────────────────────────")

yearly   = df.groupby("year").size().reset_index(name="count").sort_values("year")
yearly["cumulative"] = yearly["count"].cumsum()

print(yearly.to_string(index=False))

fig2, ax2 = plt.subplots(figsize=(13, 6))
fig2.patch.set_facecolor("#0D0D0D")
ax2.set_facecolor("#1A1A1A")

ax2.bar(yearly["year"], yearly["count"],
        color=color_bar, alpha=0.85,
        edgecolor="white", linewidth=0.4,
        label="Songs Released per Year", width=0.7)

ax3 = ax2.twinx()
ax3.plot(yearly["year"], yearly["cumulative"],
         color=color_line, linewidth=2.5,
         marker="o", markersize=5,
         label="Cumulative Total")
ax3.fill_between(yearly["year"], yearly["cumulative"],
                 alpha=0.12, color=color_line)

# Styling
ax2.set_xlabel("Year", color="white", fontsize=11)
ax2.set_ylabel("Songs Released", color=color_bar, fontsize=11)
ax3.set_ylabel("Cumulative Total", color=color_line, fontsize=11)
ax2.set_title(
    f"Song Release Trend (2000–2023)\n{student_name}  |  {student_id}",
    color="white", fontsize=13, fontweight="bold", pad=15
)

ax2.tick_params(colors="white")
ax3.tick_params(colors=color_line)
ax2.yaxis.label.set_color(color_bar)
ax2.tick_params(axis="y", colors=color_bar)

for spine in ax2.spines.values():
    spine.set_color("#444444")
for spine in ax3.spines.values():
    spine.set_color("#444444")

lines1, labels1 = ax2.get_legend_handles_labels()
lines2, labels2 = ax3.get_legend_handles_labels()
ax2.legend(lines1 + lines2, labels1 + labels2,
           facecolor="#2A2A2A", labelcolor="white",
           fontsize=9, loc="upper left")

plt.tight_layout()
plt.savefig("ex2_release_trend.png", dpi=150, bbox_inches="tight",
            facecolor=fig2.get_facecolor())
plt.show()
print("✔  Exercise 2 chart saved.")

# ══════════════════════════════════════════════════════════════
#  EXERCISE 3 — Animated Hexbin Density Map
# ══════════════════════════════════════════════════════════════
print("\n── Exercise 3: Animated Hexbin Density Map ─────────────────")

unique_years = sorted(df["year"].unique())

fig3, ax_hex = plt.subplots(figsize=(10, 6))
fig3.patch.set_facecolor("#0D0D0D")
ax_hex.set_facecolor("#1A1A1A")

def animate(i):
    ax_hex.cla()
    ax_hex.set_facecolor("#1A1A1A")

    yr   = unique_years[i]
    sub  = df[df["year"] <= yr]   # cumulative up to year

    hb = ax_hex.hexbin(
        sub["duration_min"], sub["popularity"],
        gridsize=18, cmap=cmap_color,
        mincnt=1, alpha=0.9
    )

    ax_hex.set_xlabel("Duration (minutes)", color="white", fontsize=11)
    ax_hex.set_ylabel("Popularity", color="white", fontsize=11)
    ax_hex.set_title(
        f"Duration vs Popularity Density  —  Up to {yr}\n"
        f"{student_name}  |  {student_id}",
        color="white", fontsize=12, fontweight="bold"
    )
    ax_hex.tick_params(colors="white")
    for spine in ax_hex.spines.values():
        spine.set_color("#444444")

    ax_hex.set_xlim(df["duration_min"].min() - 0.2,
                    df["duration_min"].max() + 0.2)
    ax_hex.set_ylim(35, 105)

    ax_hex.text(0.98, 0.03, f"n = {len(sub):,} songs",
                transform=ax_hex.transAxes,
                ha="right", va="bottom",
                color="white", fontsize=9, alpha=0.8)

ani = animation.FuncAnimation(
    fig3, animate,
    frames=len(unique_years),
    interval=500,
    repeat=True
)

writer = PillowWriter(fps=2)
ani.save("ex3_hexbin_animation.gif", writer=writer,
         savefig_kwargs={"facecolor": "#0D0D0D"})
plt.show()
print("✔  Exercise 3 animation saved as ex3_hexbin_animation.gif")

print("\n" + "=" * 60)
print(f"  ✔  All 3 exercises completed.")
print(f"  Student : {student_name}  |  ID: {student_id}")
print("=" * 60)