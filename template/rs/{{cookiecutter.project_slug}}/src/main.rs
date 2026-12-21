fn greeting() -> &'static str {
    "Hello from {{cookiecutter.project_slug}}!"
}

fn main() {
    println!("{}", greeting());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greeting_mentions_project() {
        assert_eq!(greeting(), "Hello from {{cookiecutter.project_slug}}!");
    }
}
