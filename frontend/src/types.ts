export type MemoryLayer = 'profile' | 'episodic';

export type ThemeMode = 'auto' | 'light' | 'dark';

export type ProviderProtocol = 'openai' | 'deepseek' | 'gemini' | 'ollama';

export interface ProviderPreset {
  id: string;
  name: string;
  protocol: ProviderProtocol;
  base_url: string;
  default_models: string[];
  requires_key: boolean;
}

export type ProviderProbeMode = 'models' | 'chat';

export interface ModelProvider {
  id: string;
  name: string;
  base_url: string;
  protocol?: ProviderProtocol;
  models: string[];
  is_enabled: boolean;
  has_key: boolean;
  masked_key?: string;
  created_at?: string;
}

export interface ProviderUpsertPayload {
  id: string;
  name: string;
  base_url: string;
  protocol?: ProviderProtocol;
  api_key: string;
  api_key_action?: 'keep' | 'replace' | 'clear';
  models: string[];
  is_enabled?: boolean;
}

export interface ProviderTestPayload {
  provider_id?: string;
  base_url: string;
  api_key: string;
  probe_mode?: ProviderProbeMode;
  model?: string;
}

export interface ProviderTestResult {
  ok: boolean;
  models: string[];
}

export interface Conversation {
  id: string;
  title: string;
  active_provider_id: string;
  active_model: string;
  memory_enabled: boolean;
  active_skills: string[];
  space_id?: string;
  preset_id?: string;
  created_at: string;
  updated_at: string;
}

export interface SpaceInfo {
  id: string;
  name: string;
  description?: string;
  allow_cross_session_recall?: boolean;
  note_revision?: number;
  recall_revision?: number;
  note_count?: number;
  episode_count?: number;
  pending_suggestion_count?: number;
  document_count?: number;
  created_at?: string;
  updated_at?: string;
}

export interface PresetInfo {
  id: string;
  name: string;
  space_id: string;
  system_style?: string;
  default_memory_enabled?: boolean;
  is_builtin?: boolean;
  created_at?: string;
}

export type NoteOrigin = 'manual' | 'auto';
export type NoteStatus = 'active' | 'retracted' | 'archived';

export interface NoteSection {
  id: string;
  space_id: string;
  heading: string;
  content: string;
  sort_order?: number;
  is_pinned: boolean;
  origin?: NoteOrigin;
  source_episode_id?: string | null;
  source_quote?: string;
  version: number;
  previous_content?: string | null;
  status: NoteStatus;
  created_at?: string;
  updated_at?: string;
}

export interface SpaceNotebook {
  space_id: string;
  note_revision: number;
  sections: NoteSection[];
  markdown: string;
}

export type SuggestionAction = 'add' | 'replace' | 'remove';
export type SuggestionStatus = 'pending' | 'accepted' | 'rejected' | 'stale';

export interface NoteSuggestion {
  id: string;
  space_id: string;
  action: SuggestionAction;
  source_episode_id?: string | null;
  target_section_id?: string | null;
  base_version?: number;
  heading?: string;
  proposed_content: string;
  source_quote?: string;
  status: SuggestionStatus;
  created_at?: string;
  updated_at?: string;
}

export type EpisodeStatus = 'verbatim' | 'pending' | 'working' | 'compressed' | 'failed';

export interface EpisodeItem {
  id: string;
  space_id: string;
  conversation_id: string;
  turn_id: string;
  title: string;
  content: string;
  user_message_id?: string | null;
  assistant_message_id?: string | null;
  is_verbatim?: boolean;
  status: EpisodeStatus;
  error_message?: string;
  vector_fingerprint?: string;
  retracted?: boolean;
  created_at?: string;
  updated_at?: string;
}

export interface SpaceDocument {
  id: string;
  space_id: string;
  filename: string;
  chunk_count: number;
  file_format: string;
  doc_version?: number;
  is_enabled: boolean;
  created_at?: string;
  updated_at?: string;
}

export interface GateTraceEvent {
  model_name?: string;
  label: 'skip' | 'profile' | 'episodic' | string;
  confidence?: number;
  probs?: Record<string, number>;
  latency_ms?: number;
  bypassed?: boolean;
  used_context?: boolean;
  skipped_llm_call?: boolean;
  triggered_clause?: string;
}

export interface MemoryContextInfo {
  retrieval_mode?: 'none' | 'keyword' | 'hybrid' | string;
  retrieval_latency_ms?: number;
  space_id?: string;
}

export interface MemoryItem {
  id: string;
  layer: MemoryLayer;
  recall_origin?: 'unreviewed' | 'manual' | 'message';
  category: string;
  content: string;
  source_message_id?: string | null;
  source_quote?: string | null;
  confidence: number;
  score?: number;
  is_pinned: boolean;
  is_enabled: boolean;
  status: 'active' | 'archived';
  created_at: string;
  updated_at?: string;
}

export interface MemoryEvent {
  action: 'ADD' | 'UPDATE';
  gate_label?: string;
  memory: MemoryItem;
  undone?: boolean;
}

export interface ToolCallEvent {
  call_id: string;
  name: string;
  status: 'running' | 'done' | 'error' | string;
  arguments?: Record<string, unknown> | string;
  result?: string;
}

export type SourceKind =
  | 'profile'
  | 'pinned'
  | 'recall'
  | 'note_section'
  | 'episode'
  | 'document_chunk'
  | 'current_summary'
  | 'history_summary';

// 引用是发送时的快照，不等同于可以编辑的记忆卡片。
export interface ContextReference {
  id: string;
  content: string;
  source_kind?: SourceKind;
  source_label?: string;
  heading?: string;
  title?: string;
  filename?: string;
  heading_path?: string;
  recall_origin?: MemoryItem['recall_origin'];
  conversation_id?: string;
  conversation_title?: string | null;
  turn_id?: string;
  space_id?: string;
  document_id?: string;
  chunk_index?: number;
  score?: number | null;
  layer?: MemoryLayer;
  is_pinned?: boolean;
}

export type WorkerChoice = { mode: 'follow' } | { mode: 'fixed'; providerId: string; model: string } | { mode: 'invalid' };

export interface HealthResponse {
  embedding?: { backend?: string; semantic?: boolean; space_id?: string; reason?: string | null };
  embedder_backend?: string;
  features?: { spaces?: boolean; hybrid_index?: boolean };
  storage?: { status?: string; writable?: boolean; schema_version?: number; hint?: string };
  memory_gate?: { available?: boolean; active_backend?: string; available_backends?: string[] };
}

export type NoteUpdateNotice = { note: NoteSection; undone?: boolean };

export interface MessageAttachment {
  id: string;
  conversation_id?: string;
  message_id?: string;
  filename: string;
  mime_type: string;
  size_bytes: number;
  width: number;
  height: number;
  url: string;
  created_at?: string;
}

export interface PendingImageAttachment {
  localId: string;
  file: File;
  filename: string;
  mimeType: string;
  previewUrl: string;
  dataBase64: string;
  width: number;
  height: number;
  sizeBytes: number;
}

export interface ChatMessage {
  id: string;
  conversation_id: string;
  role: 'user' | 'assistant' | 'tool';
  content: string;
  model_used?: string | null;
  tool_calls?: ToolCallEvent[];
  memory_refs: ContextReference[];
  memory_events: MemoryEvent[];
  note_updates?: NoteUpdateNotice[];
  streaming?: boolean;
  reasoning?: string;
  reasoning_streaming?: boolean;
  clientKey?: string;
  turn_id?: string | null;
  deliveryNote?: string;
  postprocess_errors?: Partial<Record<'memory' | 'summary', string>>;
  delivery_status?: 'complete' | 'pending' | 'failed' | 'cancelled';
  memory_allowed?: boolean | null;
  gate_trace?: GateTraceEvent;
  retrieval_mode?: MemoryContextInfo['retrieval_mode'];
  retrieval_latency_ms?: number;
  space_id?: string;
  created_at?: string;
  attachments?: MessageAttachment[];
}

export interface SessionSummary {
  id: string;
  conversation_id: string;
  summary_text: string;
  trusted?: boolean;
  key_topics: string[];
  covered_until_msg_id?: string | null;
  updated_at: string;
}

export interface SkillMeta {
  name: string;
  description: string;
  path?: string;
}

export interface ChatStreamParams {
  conversation_id: string;
  content: string;
  provider_id: string;
  model: string;
  memory_enabled: boolean;
  active_skills?: string[];
  worker_provider_id?: string;
  worker_model?: string;
  top_k: number;
  threshold: number;
  emit_synergy_events?: boolean;
  preset_id?: string;
  persona_style?: string;
  tone_style?: string;
  excluded_note_ids?: string[];
  auto_apply_notes?: boolean;
  attachment_ids?: string[];
}

export interface ChatStreamDonePayload {
  message_id?: string;
  source_message_id?: string;
  turn_id?: string;
  model?: string;
}

export interface ChatStreamHandlers {
  onContext: (items: ContextReference[], info?: MemoryContextInfo) => void;
  onDelta: (delta: string) => void;
  onReasoningDelta?: (delta: string) => void;
  onToolCall?: (ev: ToolCallEvent) => void;
  onMemoryUpdated: (ev: MemoryEvent) => void;
  onMemoryError: (payload: { stage?: string; message: string }) => void;
  onSummaryUpdated: (summary?: SessionSummary) => void;
  onGateTrace?: (ev: GateTraceEvent) => void;
  onEpisodeUpdated?: (episode: EpisodeItem) => void;
  onSuggestionCreated?: (suggestion: NoteSuggestion) => void;
  onNoteUpdated?: (note: NoteSection) => void;
  onDone: (payload?: ChatStreamDonePayload) => void;
}
