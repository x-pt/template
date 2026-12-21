package cmd

import "testing"

func TestRootCommandMetadata(t *testing.T) {
	if rootCmd.Name() != "{{cookiecutter.project_slug}}" {
		t.Fatalf("expected command name %q, got %q", "{{cookiecutter.project_slug}}", rootCmd.Name())
	}
	if rootCmd.Version != "{{cookiecutter.project_version}}" {
		t.Fatalf("expected version %q, got %q", "{{cookiecutter.project_version}}", rootCmd.Version)
	}
	if rootCmd.PersistentFlags().Lookup("config") == nil {
		t.Fatal("expected --config persistent flag to be registered")
	}
}
