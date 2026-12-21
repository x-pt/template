package cmd

import (
	"errors"
	"fmt"
	"os"

	"github.com/spf13/cobra"
	"github.com/spf13/viper"
)

var cfgFile string

var rootCmd = &cobra.Command{
	Use:     "{{cookiecutter.project_slug}}",
	Short:   {{ cookiecutter.project_desc | tojson }},
	Version: "{{cookiecutter.project_version}}",
	Long: `A long desc for the {{cookiecutter.project_slug}}.
Such as:
- Feature1
- Feature2
- Feature3
`,
	Run: func(cmd *cobra.Command, args []string) {
		fmt.Printf("{{cookiecutter.project_slug}} {{cookiecutter.project_version}}\n")
	},
}

func Execute() {
	err := rootCmd.Execute()
	if err != nil {
		os.Exit(1)
	}
}

func init() {
	cobra.OnInitialize(initConfig)
	rootCmd.PersistentFlags().StringVar(&cfgFile, "config", "", "config file (default is $HOME/.config/{{cookiecutter.project_slug}}/config.yaml)")
}

// initConfig reads in config file and ENV variables if set.
func initConfig() {
	if cfgFile != "" {
		// Use config file from the flag.
		viper.SetConfigFile(cfgFile)
	} else {
		viper.AddConfigPath("$HOME/.config/{{cookiecutter.project_slug}}")
		viper.AddConfigPath("./config/")

		viper.SetConfigName("config")
		viper.SetConfigType("yaml")
	}

	// set the default values
	setDefaultConfig()

	viper.AutomaticEnv() // read in environment variables that match

	// If a config file is found, read it in. Missing config files are not fatal.
	if err := viper.ReadInConfig(); err != nil {
		var notFound viper.ConfigFileNotFoundError
		if !errors.As(err, &notFound) {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
		return
	}
	fmt.Printf("Using config file: %s\n", viper.ConfigFileUsed())
}

func setDefaultConfig() {
	// Some default values
}
