import os
import csv
from datetime import datetime

class DatasetContext:
    def __init__(self, dataset_dir):
        self.dataset_dir = dataset_dir
        self.users = {}
        self.groups = {}
        self.group_members = {}
        self.businesses = {}
        self.user_business_history = {}
        self.images = {}
        self.voice_notes = {}
        self.daily_notifications = {}
        self.message_history = []
        self.message_events = {}
        self.messages = []

        self._load_all()

    def _read_csv(self, filename):
        path = os.path.join(self.dataset_dir, filename)
        if not os.path.exists(path):
            return []
        with open(path, 'r', encoding='utf-8') as f:
            return list(csv.DictReader(f))

    def _load_all(self):
        # Load users
        for r in self._read_csv("users.csv"):
            self.users[r['user_id']] = r

        # Load groups
        for r in self._read_csv("groups.csv"):
            self.groups[r['group_id']] = r

        # Load group members
        for r in self._read_csv("group_members.csv"):
            self.group_members[(r['group_id'], r['user_id'])] = r

        # Load businesses
        for r in self._read_csv("business_accounts.csv"):
            self.businesses[r['business_id']] = r

        # Load user-business history
        for r in self._read_csv("user_business_history.csv"):
            self.user_business_history[(r['user_id'], r['business_id'])] = r

        # Load image mapping
        for r in self._read_csv("images.csv"):
            self.images[r['image_id']] = r['file_path']

        # Load voice note mapping
        for r in self._read_csv("voice_notes.csv"):
            self.voice_notes[r['voice_note_id']] = r['file_path']

        # Load daily notification summary
        # Let's index by (user_id, date)
        for r in self._read_csv("daily_notification_summary.csv"):
            self.daily_notifications[(r['user_id'], r['date'])] = r

        # Load message history
        self.message_history = self._read_csv("message_history.csv")

        # Load message events
        # We index message events by message_id
        for r in self._read_csv("message_events.csv"):
            self.message_events[r['message_id']] = r

        # Load incoming messages
        self.messages = self._read_csv("messages.csv")

    def is_in_dnd(self, user_id, timestamp_str):
        if not user_id or user_id not in self.users:
            return False
        dnd_window = self.users[user_id].get('do_not_disturb_window', '')
        if not dnd_window or dnd_window == 'none' or '-' not in dnd_window:
            return False
        
        try:
            msg_dt = datetime.strptime(timestamp_str, "%Y-%m-%d %H:%M")
        except ValueError:
            try:
                msg_dt = datetime.strptime(timestamp_str, "%Y-%m-%d %H:%M:%S")
            except ValueError:
                return False

        msg_time = msg_dt.time()
        
        try:
            start_str, end_str = dnd_window.split('-')
            start_time = datetime.strptime(start_str.strip(), "%H:%M").time()
            end_time = datetime.strptime(end_str.strip(), "%H:%M").time()
            
            if start_time <= end_time:
                return start_time <= msg_time <= end_time
            else: # Spans midnight (e.g. 22:00-07:00)
                return msg_time >= start_time or msg_time <= end_time
        except Exception:
            return False

    def get_message_context(self, msg):
        user_id = msg['user_id']
        conv_type = msg['conversation_type']
        group_id = msg.get('group_id', '')
        business_id = msg.get('business_id', '')
        sender_id = msg.get('sender_user_id', '')
        created_at = msg['created_at']
        media_type = msg.get('media_type', '')
        media_id = msg.get('media_id', '')

        # Build context dict
        context = {
            'message_id': msg['message_id'],
            'user_id': user_id,
            'conversation_type': conv_type,
            'created_at': created_at,
            'message_text': msg.get('message_text', ''),
            'media_type': media_type,
            'media_id': media_id,
            'forwarded_count': int(msg.get('forwarded_count', 0) or 0),
            'user_profile': self.users.get(user_id, {}),
            'in_dnd_window': self.is_in_dnd(user_id, created_at)
        }

        # Check media paths
        if media_type == 'image' and media_id in self.images:
            context['media_file_path'] = os.path.join(self.dataset_dir, self.images[media_id])
        elif media_type == 'voice' and media_id in self.voice_notes:
            context['media_file_path'] = os.path.join(self.dataset_dir, self.voice_notes[media_id])
        else:
            context['media_file_path'] = None

        # Check direct mention
        # User is mentioned if "@u_XXX" matches their user_id, or if their name/handle is directly mentioned
        # In this dataset, mentions are like @u_010
        context['has_direct_mention'] = f"@{user_id}" in context['message_text']

        # Add Group context
        if conv_type == 'group' and group_id:
            context['group_profile'] = self.groups.get(group_id, {})
            context['group_membership'] = self.group_members.get((group_id, user_id), {})
            # Check if group is muted
            muted = context['group_membership'].get('group_muted_by_user', '0') == '1'
            context['group_is_muted'] = muted
        else:
            context['group_profile'] = {}
            context['group_membership'] = {}
            context['group_is_muted'] = False

        # Add Business context
        if conv_type == 'business' or business_id:
            biz_id = business_id
            if not biz_id and sender_id:
                biz_id = f"business_{sender_id.split('_')[-1]}"
            context['business_profile'] = self.businesses.get(biz_id, {})
            context['user_business_history'] = self.user_business_history.get((user_id, biz_id), {})
            
            # Domain Spoofing Analysis
            bp = context['business_profile']
            official_domain = bp.get('official_domain', '').strip().lower()
            sender_domain = bp.get('domain_used_by_sender', '').strip().lower()
            domain_age = int(bp.get('domain_used_by_sender_age_days', 9999) or 9999)
            reports = int(bp.get('user_reports_30d', 0) or 0)
            
            spoofing_warning = False
            if official_domain and sender_domain and official_domain != sender_domain:
                if domain_age < 30: # mismatched and brand new domain
                    spoofing_warning = True
            
            context['domain_spoofing_risk'] = spoofing_warning
            context['domain_age_days'] = domain_age
            context['business_user_reports_30d'] = reports
        else:
            context['business_profile'] = {}
            context['user_business_history'] = {}
            context['domain_spoofing_risk'] = False
            context['domain_age_days'] = 9999
            context['business_user_reports_30d'] = 0

        # Add Daily Notification Summary
        # Get date part (YYYY-MM-DD)
        msg_date = created_at.split()[0]
        context['daily_load'] = self.daily_notifications.get((user_id, msg_date), {})

        # Find historical messages between this user and sender/group
        history_list = []
        for hist_msg in self.message_history:
            if hist_msg['user_id'] != user_id:
                continue
            
            match = False
            if conv_type == 'group' and group_id and hist_msg.get('group_id') == group_id:
                match = True
            elif conv_type == 'business' and business_id and hist_msg.get('business_id') == business_id:
                match = True
            elif conv_type == 'personal' and sender_id and hist_msg.get('sender_user_id') == sender_id:
                match = True

            if match:
                ev = self.message_events.get(hist_msg['message_id'], {})
                hist_entry = {
                    'message_id': hist_msg['message_id'],
                    'created_at': hist_msg['created_at'],
                    'message_text': hist_msg.get('message_text', ''),
                    'media_type': hist_msg.get('media_type', ''),
                    'media_id': hist_msg.get('media_id', ''),
                    'forwarded_count': int(hist_msg.get('forwarded_count', 0) or 0),
                    'event': ev
                }
                history_list.append(hist_entry)

        # Sort history by date descending
        history_list.sort(key=lambda x: x['created_at'], reverse=True)
        # Limit to last 8 messages
        context['history'] = history_list[:8]

        return context
