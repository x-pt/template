-- Add Google Test package
add_requires("gtest v1.18.0", {configs = {main = true}})

-- Add test target
target("{{cookiecutter.project_slug}}-tests")
    set_targetdir("$(builddir)/bin")
    set_kind("binary")
    set_languages("cxx{{cookiecutter.cxx_standard_version}}")
    add_files("*.cpp")
    add_deps("{{cookiecutter.package_name}}_lib")
    add_packages("gtest", "cuda")
    on_load(function (target)
        import("detect.sdks.find_cuda")
        local cuda = find_cuda()
        if cuda and cuda.includedirs then
            target:add("includedirs", cuda.includedirs)
        end
    end)

    -- Define test run command
    -- after_build(function (target)
    --     os.exec("%s", target:targetfile())
    -- end)
