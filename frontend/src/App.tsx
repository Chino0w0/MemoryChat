import { useEffect, useState } from 'react';
import { ChatArea } from './components/ChatArea';
import { MemoryDrawer } from './components/MemoryDrawer';
import { ModelSettings } from './components/ModelSettings';
import { Sidebar } from './components/Sidebar';
import { AboutMeReaderModal } from './components/memory/AboutMeReaderModal';
import { PersonaModal } from './components/memory/PersonaModal';
import { ToneModal } from './components/memory/ToneModal';
import { useChatStore } from './store/useChatStore';
import type { ThemeMode } from './types';

function readInitialTheme(): ThemeMode {
  try {
    const saved = window.localStorage.getItem('mc-theme');
    if (saved === 'light' || saved === 'dark' || saved === 'auto') {
      return saved;
    }
  } catch {
    // Ignore storage errors in restricted environments
  }
  return 'auto';
}

export default function App() {
  const [theme, setTheme] = useState<ThemeMode>(readInitialTheme);
  const activeConvId = useChatStore(s => s.activeConvId);
  const bootstrap = useChatStore((s) => s.bootstrap);

  useEffect(() => {
    void bootstrap();
  }, [bootstrap]);

  useEffect(() => {
    const compact = window.matchMedia?.('(max-width: 767px)');
    if (!compact) return;
    // 从桌面缩到手机宽度时，侧栏变为浮层，不应盖住刚解锁的聊天框。
    const dismissPanels = (event: MediaQueryListEvent) => {
      if (event.matches) {
        const store = useChatStore.getState();
        store.setSidebarOpen(false);
        store.setDrawerOpen(false);
      }
    };
    compact.addEventListener('change', dismissPanels);
    return () => compact.removeEventListener('change', dismissPanels);
  }, []);

  useEffect(() => {
    const root = document.documentElement;
    if (theme === 'auto') {
      root.removeAttribute('data-theme');
    } else {
      root.setAttribute('data-theme', theme);
    }
    try {
      window.localStorage.setItem('mc-theme', theme);
    } catch {
      // Ignore storage errors
    }
  }, [theme]);

  return (
    <div className="relative flex h-dvh w-full overflow-hidden">
      <Sidebar theme={theme} onChangeTheme={setTheme} />
      <ChatArea key={activeConvId ?? 'new'} />
      <MemoryDrawer />
      <ModelSettings />
      <AboutMeReaderModal />
      <PersonaModal />
      <ToneModal />
    </div>
  );
}
