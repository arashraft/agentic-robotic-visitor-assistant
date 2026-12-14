import unittest
from run_summary import summarize


class SummaryTests(unittest.TestCase):
    def test_two_sessions_two_people_and_one_update(self):
        records = [
            dict(event='GALLERY_LOADED', wall_s=1, records=0, directory='gpu'),
            dict(event='PERSON_VISITED', wall_s=2, person='person_0001', new_record=True, count=1),
            dict(event='GALLERY_LOADED', wall_s=3, records=1, directory='gpu'),
            dict(event='PERSON_VISITED', wall_s=4, person='person_0002', new_record=True, count=2),
            dict(event='PERSON_VISITED', wall_s=5, person='person_0001', new_record=False, count=2),
        ]
        s = summarize(list(reversed(records)))
        self.assertEqual(s['new_records_this_run'], 2)
        self.assertEqual(s['capture_visits'], 3)
        self.assertEqual(s['existing_record_updates'], 1)
        self.assertEqual(s['console_sessions'][1]['new_ids'], ['person_0002'])
        self.assertEqual(s['console_sessions'][1]['last_reported_gallery_count'], 2)

    def test_loaded_records_do_not_count_as_new_and_timeouts_stay_separate(self):
        s = summarize(
            [
                dict(event='GALLERY_LOADED', records=5, directory='gpu'),
                dict(event='HEARTBEAT_TIMEOUT', timeout_kind='UDP_RECEIVE_GAP', udp_age_s=0.452),
            ]
        )
        self.assertEqual(s['new_records_this_run'], 0)
        self.assertEqual(s['console_sessions'][0]['loaded_records'], 5)
        self.assertEqual(s['heartbeat_timeouts'][0]['timeout_kind'], 'UDP_RECEIVE_GAP')
