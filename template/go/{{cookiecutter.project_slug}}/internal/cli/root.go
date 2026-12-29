package cli

import (
	"context"
	"fmt"

	"github.com/spf13/cobra"

	"github.com/{{cookiecutter.__gh_slug}}/internal/config"
)

// Version is the application version. Release builds override it with ldflags.
var Version = "{{cookiecutter.project_version}}"

type options struct {
	configFile string
}

// NewRootCmd constructs the root Cobra command.
func NewRootCmd() *cobra.Command {
	opts := &options{}
	appName := "{{cookiecutter.project_slug}}"

	cmd := &cobra.Command{
		Use:           "{{cookiecutter.project_slug}}",
		Short:         {{ cookiecutter.project_desc | tojson }},
		Long:          {{ cookiecutter.project_desc | tojson }},
		Version:       Version,
		SilenceUsage:  true,
		SilenceErrors: true,
		PersistentPreRunE: func(_ *cobra.Command, _ []string) error {
			cfg, err := config.Load(opts.configFile)
			if err != nil {
				return err
			}
			if name := config.AppName(cfg); name != "" {
				appName = name
			}
			return nil
		},
		RunE: func(cmd *cobra.Command, _ []string) error {
			_, err := fmt.Fprintf(cmd.OutOrStdout(), "%s %s\n", appName, cmd.Version)
			return err
		},
	}
	cmd.PersistentFlags().StringVar(
		&opts.configFile,
		"config",
		"",
		"config file (default: platform config directory/{{cookiecutter.project_slug}}/config.yaml or ./config/config.yaml)",
	)
	return cmd
}

// ExecuteContext runs the root command with ctx.
func ExecuteContext(ctx context.Context) error {
	return NewRootCmd().ExecuteContext(ctx)
}
