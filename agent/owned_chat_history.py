"""Internal verified-chat provenance for native history read after turn admission.

Everything here goes through the profile's storage interface handle: the rooted tip, the owner
row and the lease are read from the store, never from a handle the caller happens to hold.
"""
from dataclasses import dataclass
import time


@dataclass(frozen=True)
class OwnedChatHistory:
    root_session_id: str
    profile: str
    subject: str
    chat: str

    def matches_row(self, store, row):
        if row is None or row.profile_name != self.profile or row.source != 'api_server':
            return False
        if (row.user_id, row.chat_id) == (self.subject, self.chat):
            return True
        # Authority-bound roots and their compression children carry the API
        # peer on the row. Require both the exact transport and the OWUI owner.
        binding = store.bindings.api_binding(self.root_session_id)
        if (binding is None or binding.session_id != self.root_session_id
                or binding.storage_source != 'api_server' or row.user_id != 'api'
                or row.chat_id != self.root_session_id or row.session_key != binding.route
                or not row.origin or row.origin != binding.entry.get('origin')
                or row.origin.get('platform') != 'api_server'
                or row.origin.get('chat_id') != self.root_session_id
                or row.origin.get('user_id') != 'api'):
            return False
        if binding.archive_owner is not None:
            return binding.archive_owner == (self.profile, self.subject, self.chat)
        # Older bindings discarded the owner columns. Only native admissions
        # with a retained, ingress-verified artifact origin can corroborate them.
        admissions = store.admissions.match(session_id=self.root_session_id)
        if not admissions:
            return False
        for admission in admissions:
            origin = admission.payload.get('api_turn_v1', {}).get('authored_origin') or {}
            if (admission.principal_id != 'api' or admission.target_session_id != self.root_session_id
                    or (origin.get('subject_id'), origin.get('chat_id')) != (self.subject, self.chat)):
                return False
        return True

    def load_after_admission(self, store, session_id, holder):
        """Never move to another tip while holding a lease for the old session."""
        from persistence.conversation.messages import ConversationRequest
        from persistence.conversation.sessions import SessionId

        sid = SessionId(session_id)

        def validate():
            if store.lineage.tip(self.root_session_id) != session_id:
                raise ValueError('Owned archive chat rotated before admission')
            row = store.sessions.get(sid)
            if not self.matches_row(store, row) or row.ended_at is not None:
                raise ValueError('Owned archive chat owner or live state changed')
            expiry = store.coordination.turn_lease_expires_at(session_id=sid, holder=holder)
            if expiry is None or expiry <= time.time():
                raise ValueError('Owned archive chat lease no longer held')

        validate()
        # Same replay projection the ordinary history loader uses: repaired alternation with the
        # compaction summary markers kept, so a rotated handoff stays typed.
        history = [message.as_openai_message()
                   for message in store.messages.read_conversation(sid, ConversationRequest(repair_alternation=True))]
        validate()
        return history
