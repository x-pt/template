package config

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/spf13/viper"
)

const (
	envPrefix   = "{{ cookiecutter.project_slug | replace('-', '_') | upper }}"
	defaultName = "{{cookiecutter.project_slug}}"
)

// Load reads optional YAML configuration from explicitPath or the standard
// platform config directory and ./config. Missing config files are ignored.
func Load(explicitPath string) (*viper.Viper, error) {
	v := viper.New()
	v.SetDefault("app.name", defaultName)
	v.SetEnvPrefix(envPrefix)
	v.SetEnvKeyReplacer(strings.NewReplacer(".", "_", "-", "_"))
	v.AutomaticEnv()

	if explicitPath != "" {
		v.SetConfigFile(explicitPath)
	} else {
		if dir, err := os.UserConfigDir(); err == nil {
			v.AddConfigPath(filepath.Join(dir, "{{cookiecutter.project_slug}}"))
		}
		v.AddConfigPath("./config")
		v.SetConfigName("config")
		v.SetConfigType("yaml")
	}

	if err := v.ReadInConfig(); err != nil {
		var notFound viper.ConfigFileNotFoundError
		if explicitPath == "" && errors.As(err, &notFound) {
			return v, nil
		}
		return nil, fmt.Errorf("read config: %w", err)
	}
	return v, nil
}

// AppName returns the configured application name.
func AppName(v *viper.Viper) string {
	if v == nil {
		return defaultName
	}
	return v.GetString("app.name")
}
