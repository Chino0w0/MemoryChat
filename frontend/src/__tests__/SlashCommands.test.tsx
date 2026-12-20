import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { filterSlashCommands, slashCommands } from '../slashCommands';

const sendMessage = vi.fn();
vi.mock('../store/useChatStore', () => ({
  useChatStore: () => ({
    incognito: false, streaming: false, providers: [], selectedProviderId: '', selectedModel: '', worker: '', drawerOpen: false,
    memories: [], skills: [], activeSkills: [], loading: false, loadFailed: false, health: null, presets: [], activePersonaId: 'default', builtinPersonaOverrides: {},
    noteSections: [], excludedNoteIdsByPersona: {}, activeToneId: 'original', toneOverrides: {}, customTones: [],
    setNotice: vi.fn(), setDrawerOpen: vi.fn(), setSettingsOpen: vi.fn(), openDrawerTab: vi.fn(), selectTone: vi.fn(), setToneModalOpen: vi.fn(),
    toggleIncognito: vi.fn(), toggleSkill: vi.fn(), sendMessage, stopStreaming: vi.fn(),
  }),
}));

import { ChatComposer } from '../components/chat/ChatComposer';

function renderComposer() {
  return render(<ChatComposer placement="centered" readOnly={false} />);
}

describe('slash commands', () => {
  beforeEach(() => sendMessage.mockClear());

  it('filters all six commands and matches metadata', () => {
    expect(filterSlashCommands('/')).toHaveLength(6);
    expect(filterSlashCommands('/审')).toEqual([slashCommands[1]]);
  });

  it('opens at a leading slash and inserts with arrows plus Enter without sending', async () => {
    renderComposer();
    const input = screen.getByLabelText('消息输入框');
    fireEvent.change(input, { target: { value: '/' } });
    expect(screen.getAllByRole('option')).toHaveLength(6);
    fireEvent.keyDown(input, { key: 'ArrowDown' });
    fireEvent.keyDown(input, { key: 'Enter' });
    expect(input).toHaveValue(slashCommands[1].template);
    await waitFor(() => expect(input).toHaveFocus());
    expect(sendMessage).not.toHaveBeenCalled();
  });

  it('dismisses on Escape and reopens after the draft changes', () => {
    renderComposer();
    const input = screen.getByLabelText('消息输入框');
    fireEvent.change(input, { target: { value: '/' } });
    fireEvent.keyDown(input, { key: 'Escape' });
    expect(screen.queryByRole('listbox')).toBeNull();
    fireEvent.change(input, { target: { value: '/审' } });
    expect(screen.getByRole('listbox')).toBeInTheDocument();
  });

  it('does not open for non-leading or spaced paths', () => {
    renderComposer();
    const input = screen.getByLabelText('消息输入框');
    fireEvent.change(input, { target: { value: '帮我查 /api/health' } });
    expect(screen.queryByRole('listbox')).toBeNull();
    fireEvent.change(input, { target: { value: '/api/health 报错' } });
    expect(screen.queryByRole('listbox')).toBeNull();
  });

  it('does not hijack Enter during IME composition', () => {
    renderComposer();
    const input = screen.getByLabelText('消息输入框');
    fireEvent.change(input, { target: { value: '/' } });
    fireEvent.compositionStart(input);
    fireEvent.keyDown(input, { key: 'Enter', isComposing: true });
    expect(input).toHaveValue('/');
    expect(sendMessage).not.toHaveBeenCalled();
  });

  it('inserts from a mouse click without sending', async () => {
    renderComposer();
    const input = screen.getByLabelText('消息输入框');
    fireEvent.change(input, { target: { value: '/审' } });
    fireEvent.mouseDown(screen.getByRole('option'));
    fireEvent.click(screen.getByRole('option'));
    await waitFor(() => expect(input).toHaveValue(slashCommands[1].template));
    expect(input).toHaveFocus();
    expect(sendMessage).not.toHaveBeenCalled();
  });
});
