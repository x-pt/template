package config

import (
	"os"
	"path/filepath"
	"testing"
)

func TestLoadDefaults(t *testing.T) {
	t.Chdir(t.TempDir())
	t.Setenv("XDG_CONFIG_HOME", t.TempDir())

	v, err := Load("")
	if err != nil {
		t.Fatalf("Load() error = %v", err)
	}
	if got := AppName(v); got != defaultName {
		t.Fatalf("AppName() = %q, want %q", got, defaultName)
	}
}

func TestLoadExplicitFileAndEnvironmentPrecedence(t *testing.T) {
	path := filepath.Join(t.TempDir(), "config.yaml")
	if err := os.WriteFile(path, []byte("app:\n  name: from-file\n"), 0o600); err != nil {
		t.Fatalf("write config: %v", err)
	}

	v, err := Load(path)
	if err != nil {
		t.Fatalf("Load() error = %v", err)
	}
	if v.ConfigFileUsed() != path {
		t.Fatalf("ConfigFileUsed() = %q, want %q", v.ConfigFileUsed(), path)
	}
	if got := AppName(v); got != "from-file" {
		t.Fatalf("AppName() = %q, want from-file", got)
	}

	t.Setenv(envPrefix+"_APP_NAME", "from-env")
	v, err = Load(path)
	if err != nil {
		t.Fatalf("Load() with env error = %v", err)
	}
	if got := AppName(v); got != "from-env" {
		t.Fatalf("AppName() = %q, want from-env", got)
	}
}

func TestLoadRejectsInvalidConfig(t *testing.T) {
	path := filepath.Join(t.TempDir(), "invalid.yaml")
	if err := os.WriteFile(path, []byte("app: [invalid\n"), 0o600); err != nil {
		t.Fatalf("write invalid config: %v", err)
	}
	if _, err := Load(path); err == nil {
		t.Fatal("Load() expected error for invalid YAML")
	}
}

func TestLoadRejectsMissingExplicitFile(t *testing.T) {
	if _, err := Load(filepath.Join(t.TempDir(), "missing.yaml")); err == nil {
		t.Fatal("Load() expected error for missing explicit config")
	}
}
