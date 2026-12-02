fn main() {
    println!("{}", greet("rust-test"));
}

fn greet(name: &str) -> String {
    format!("Hello from {name}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greet_includes_the_name() {
        assert_eq!(greet("rust-test"), "Hello from rust-test");
    }
}
