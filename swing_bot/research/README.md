# סקריפטי המחקר

הקוד שהפיק את המספרים ב-[`RESEARCH.md`](../RESEARCH.md). הבוט עצמו לא משתמש בו. היחיד שנחוץ לבדיקות האוטומטיות הוא `engine2.py`.

**הנתונים לא נמצאים כאן**: הם כבדים, והרישיון שלהם הוא לשימוש אישי. הסקריפטים קוראים וכותבים בתיקייה `swing_bot/data/` ומריצים אותם מתוך `swing_bot/research/`. בנוסף ל-`requirements.txt` צריך `pyarrow`, `lightgbm` ו-`scikit-learn`.

| שלב | קבצים |
|---|---|
| הורדה: מחירים מ-Yahoo, מניות שנמחקו ורשימות Zacks מ-DoltHub | `dl_*.py`, `yahoo.py`, `dolt.py` |
| סיווג סימולים, חברות שנמחקו, סימולים שמוחזרו | `classify.py`, `mkdead.py`, `addreuse.py`, `target.py`, `mkpx.py` |
| טבלת המחירים ואינדיקטורים | `panel.py`, `full.py`, `load.py`, `feats.py`, `dec.py` |
| מנועי סימולציה | `engine.py` (יומי), `engine2.py` (החלטה שבועית, הרבה תיקים במקביל) |
| איתותים מוכרים, תיקים, למידת מכונה, תזמון המדד | `ev1.py`, `p1.py`, `mlfeat.py` + `mkds.py` + `wf.py`, `etf.py`, `spmo.py` |
| רשימת Strong Buy | `zk.py`, `wk.py`, `p2.py`, `p3.py` |
| סיבוב 1: 28 שנות מחירים, הטענות של Zuckerman, האסטרטגיה הדינמית | `rounds*.py`, `timing.py` |
| סיבוב 2: מידע על החברות, כולל תיקוני הנתונים | `info_*.py` |
| סיבוב 3: סקטורים וקרנות סל | `sector_*.py` |
| סיבובים 4-5: מדדים גדולים ומדינות | `world_*.py`, `country_*.py` |
| סיבוב 6: קרנות מנוהלות | `fund_*.py` |
| סיבוב 7: קרנות סל ומדדים בישראל | `il_*.py` |
| סיבוב 8: החזקה לחודשים ודוחות כספיים | `slow_*.py` |
| מי זינקו פי 5, ומה קורה אחרי ווליום חריג | `winners.py`, `volume_check.py` |
| סיבוב 9: פערים בין מניות ובתוך היום | `gaps_*.py`, `minute_lag.py` |
| סיבוב 10: איכות, ממוצע 200 שבועות ו-RSI | `turn_*.py` |
| סיבוב 11: דרכי כניסה, DCA וסולם | `entry_rounds.py` |
| סיבוב 12: מתי מוכרים | `exit_rounds.py` |
| סיבוב 13: תזמון מדד רחב | `index_timing.py`, `index_cape.py` |
| האם 15% לשנה אפשרי, מינוף | `fifteen.py`, `fifteen_tax.py` |
| סיבוב 14: חברות קטנות שהפכו לענקיות | `small_data.py`, `small_rounds.py`, `small_more.py`, `small_save.py` |
| סיבוב 15: בוט האנליסט | `analyst_rounds.py` |
| סיבוב 16: משקלים לוועדה | `vote_rounds.py` |
| סיבוב 17: מניות דואליות ותיק ממונף | `dual_data.py`, `dual_rounds.py`, `dual_break.py`, `dual_intra.py`, `dual_real.py`, `lever_rounds.py`, `combo15.py` |
| סיבוב 18: מעקב אחרי ממליצים | `scouts_test.py`, `cong_data.py`, `cong_rounds.py` |
| סיבוב 19: הסוחר | `trader_rounds.py`, `trader_break.py`, `trader_size.py`, `trader_parity.py`, `trader_cash.py`, `trader_funds.py`, `trader_info.py` |
| סיבוב 20: ליגה של 50 בוטים | `league_rounds.py` |
| סיבוב 21: 20 רעיונות חדשים | `ideas_rounds.py`, `ideas_break.py`, `league_past.py` |
| סיבוב 22: שילוב פרמטרים בכל הבוטים | `combo_rounds.py`, `trader_years2.py` |
| סיבוב 23: ימים וחודשים | `calendar_days.py` |
| סיבוב 24: קנייה בפתיחה או אחרי שעה | `first_hour_data.py`, `first_hour.py` |
| הסוחר, שנה אחר שנה | `trader_years.py` |
| בדיקת השבועות החסרים | `thin2.py` |
| השפעת הדולר-שקל | `shekel.py` |
| השוואת הבוט החי למחקר | `parity_*.py`, `replay_run.py` |
| הכללים הקפואים, בדיקת 2026 והמספרים הסופיים | `final.py`, `holdout.py`, `repnum.py`, `gate.py`, `curves.py` |

`holdout.py` הורץ פעם אחת בלבד, אחרי commit `566ac7c`. מאז 2026 כבר לא יכולה לשמש כבדיקה נקייה.

**Last year's winners (protocols 30-32):** `last_year_winner.py` one stock a year; `last_year_winners_tax.py` one or five, after tax, with the 200-day condition; `last_year_winners_hold.py` selling only after a losing year; `last_year_winners_september.py` September, the condition every month, and how long it takes to know; `winners_risk_data.py` and `winners_risk.py` protocol 34, less risk, `winners_risk_whole.py` 1996-2026 in one line and protocol 35, `winners_risk_recent.py` the same for the recent years, `winners_monte_carlo.py` protocol 36, `winners_risk_papers.py` protocol 37, `winners_recent_weight.py` protocol 38, `winners_combinations.py` and `winners_combinations_since.py` protocol 40, `winners_learning.py` protocol 42 (run it before `winners_past.py`); `winners_past.py` the simulation of the league's winners bots for the page.
