## Regression tests for the real-data build (CMS Transparency in Coverage PUF).
import numpy as np
import pandas as pd
import pytest
from health_claim_denials import real_tic as T


## Minimal raw frame shaped like the 2022-23 release, where "Denied_Out_of_Network" is a REASON column.
def old_release():
    return pd.DataFrame({"puf_year": [2023], "market": ["Ind QHP"], "QHP/SADP": ["QHP"], "State": ["AK"], "Issuer_ID": [1], "Issuer_Name": ["A"],
                         "Plan_ID": ["p1"], "Plan_Type": ["PPO"], "Metal_Level": ["Silver"], "Plan_Number_Claims_Received": ["259,304"],
                         "Plan_Number_Claims_Denied": [59633], "Plan_Number_Claims_Denied_Out_of_Network": [143],
                         "Plan_Number_Claims_Denied_Other": [59490], "Issuer_Claims_Received": [603348], "Issuer_Claims_Denials": [143208]})


## Bug found 2026-12-10: the reason column was added as a network total, giving a 0.2 percent denial rate instead of 23.
def test_old_release_out_of_network_is_a_reason_not_a_total():
    d = T.clean(old_release())
    assert d.loc[0, "plan_denied"] == 59633 and d.loc[0, "reason_out_of_network"] == 143


## Suppression markers (*, **, ***, N/A) must become missing, not zero, and commas must parse.
def test_suppressed_markers_are_missing():
    s = T.to_num(pd.Series(["*", "**", "***", "N/A", "1,234", 5]))
    assert s.isna().tolist() == [True, True, True, True, False, False] and s.iloc[4] == 1234


## In 2024+ releases the in- and out-of-network counts are added together.
def test_new_release_adds_networks():
    r = old_release().drop(columns=["Plan_Number_Claims_Received", "Plan_Number_Claims_Denied"]).assign(
        puf_year=2025, **{"QHP or SADP?": "QHP", "Plan_Number_Claims_Received_In_Network": 90, "Plan_Number_Claims_Received_Out_of_Network": 10,
                          "Plan_Number_Claims_Denied_In_Network": 15, "Plan_Number_Claims_Denied_Out_of_Network": 5})
    d = T.clean(r)
    assert d.loc[0, "plan_received"] == 100 and d.loc[0, "plan_denied"] == 20


## Rows with denied above received, or zero received, are dropped from the plan table.
def test_plan_table_drops_impossible_rows():
    d = pd.DataFrame({"plan_received": [100, 100, 0, np.nan], "plan_denied": [10, 150, 0, 5]})
    for c in ("issuer_received", "issuer_denied", "int_filed", "int_over", "ext_filed", "ext_over"): d[c] = 0
    assert len(T.plan_table(d)) == 1


## Minimal raw frame shaped like the 2027 release (data year 2025): plan counts split by network and behavioral health,
## reasons split by network, "Out_Of_Network" capitalised on issuer columns, appeals split into claims and pre-service requests.
def release_2027():
    r = {"puf_year": 2027, "market": "Ind QHP", "QHP or SADP?": "QHP", "State": "AK", "Issuer_ID": 1, "Issuer_Name": "A", "Plan_ID": "p1",
         "Plan_Type": "PPO", "Metal_Level": "Silver",
         "Plan_Number_Claims_Received_In_Network_Non_Behavioral_Health": 800, "Plan_Number_Claims_Received_In_Network_Behavioral_Health_Only": 100,
         "Plan_Number_Claims_Received_Out_Of_Network_Non_Behavioral_Health": 60, "Plan_Number_Claims_Received_Out_Of_Network_Behavioral_Health_Only": 40,
         "Plan_Number_Claims_Denied_In_Network_Non_Behavioral_Health": 160, "Plan_Number_Claims_Denied_In_Network_Behavioral_Health_Only": 20,
         "Plan_Number_Claims_Denied_Out_Of_Network_Non_Behavioral_Health": 12, "Plan_Number_Claims_Denied_Out_Of_Network_Behavioral_Health_Only": 8,
         "Plan_Number_Claims_Denied_Referral_Required_In_Network": 5, "Plan_Number_Claims_Denied_Referral_Required_Out_Of_Network": 3,
         "Plan_Number_Claims_Denied_Other_In_Network": 100, "Plan_Number_Claims_Denied_Other_Out_Of_Network": 7,
         "Plan_Number_Claims_Denied_Due_To_Out_Of_Network_Provider": 9,
         "Issuer_Claims_Received_In_Network": 9000, "Issuer_Claims_Received_Out_Of_Network": 1000,
         "Issuer_Claims_Denied_In_Network": 1800, "Issuer_Claims_Denied_Out_Of_Network": 200,
         "Issuer_Internal_Appeals_Claims_Filed": 50, "Issuer_Number_Internal_Appeals_Claims_Overturned": 20,
         "Issuer_Internal_Appeals_Pre_Service_Benefit_Requests_Filed": 30, "Issuer_Number_Internal_Appeals_Pre_Service_Benefit_Requests_Overturned": 25}
    return pd.DataFrame([r])


## 2027 release: the four plan counts are added, each reason is in plus out of network, and "out of network" is the provider column.
def test_2027_release_adds_four_way_counts_and_reasons():
    d = T.clean(release_2027())
    assert d.loc[0, "plan_received"] == 1000 and d.loc[0, "plan_denied"] == 200
    assert d.loc[0, "reason_referral"] == 8 and d.loc[0, "reason_other"] == 107 and d.loc[0, "reason_out_of_network"] == 9
    assert d.loc[0, "data_year"] == 2025


## 2027 release: issuer totals use the capitalised "Out_Of_Network" columns, and appeals are about claims only (pre-service requests excluded).
def test_2027_release_issuer_totals_and_claims_only_appeals():
    d = T.clean(release_2027())
    assert d.loc[0, "issuer_received"] == 10000 and d.loc[0, "issuer_denied"] == 2000
    assert d.loc[0, "int_filed"] == 50 and d.loc[0, "int_over"] == 20


## A 2027 row must not disturb 2022-23 rows built in the same table (columns of the old layout stay in force for old releases).
def test_old_and_2027_rows_together_keep_their_own_layout():
    d = T.clean(pd.concat([old_release(), release_2027()], ignore_index=True))
    assert d["plan_denied"].tolist() == [59633, 200] and d["plan_received"].tolist() == [259304, 1000]
    assert d["issuer_denied"].tolist() == [143208, 2000]


## Bug class found 2026-12-28: a release with unrecognised columns gives all-missing counts and would vanish from the tables silently.
def test_unrecognised_release_fails_loudly():
    r = release_2027()
    r = r[[c for c in r.columns if not c.startswith(("Plan_Number", "Issuer_"))]]
    d = T.clean(pd.concat([old_release(), r], ignore_index=True))
    with pytest.raises(ValueError, match="2027"):
        T.check_every_release_parsed(d)
    T.check_every_release_parsed(T.clean(pd.concat([old_release(), release_2027()], ignore_index=True)))
